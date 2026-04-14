# Network Intrusion Detection on NSL-KDD

A supervised machine learning project that classifies network connections as
normal traffic or one of four attack families (DoS, Probe, R2L, U2R) using the
NSL-KDD dataset. It also supports a simpler binary mode (normal vs attack).

The point of this project is not chasing a leaderboard number. NSL-KDD is built
so that the test set contains attack variants that barely appear in training, so
the more interesting story is how the models generalize when the data shifts
under them. That gap turned out to be the main finding (see Results below).

This is a learning and portfolio project. The traffic is from 2009 and this is
not a production IDS.

## Dataset

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) is a cleaned version of the
old KDD'99 set with the duplicate rows removed. The files live in `data/raw/`:

- `KDDTrain+.txt`, 125,973 rows
- `KDDTest+.txt`, 22,544 rows

Each row has 41 features (38 numeric, plus three categorical ones: protocol_type,
service, flag), a label, and a difficulty score that I drop since it is metadata
rather than a real feature.

If you need to fetch the files again:

```bash
cd data/raw
curl -sSLO https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt
curl -sSLO https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running it

```bash
python src/eda.py                        # class distribution and correlation plots
python src/train.py --target category    # 5-class, LightGBM with 5-fold CV (default)
python src/train.py --target is_attack   # binary, also prints FPR and ROC-AUC
python src/train.py --model logreg       # logistic regression baseline
python src/train.py --smote              # add SMOTE oversampling
python src/explain.py                    # SHAP, what drives each attack class
```

## How it is set up

A few choices that I think matter more than the model itself:

- **No data leakage.** Scaling, one-hot encoding and SMOTE all live inside the
  pipeline, so they are re-fit on each cross-validation fold. SMOTE is an
  imbalanced-learn pipeline step, which means it only resamples the training fold
  and never the fold being scored. Resampling before the split is a common way to
  accidentally leak information and inflate scores, so I avoided it.
- **Honest validation.** Models and settings are compared on stratified 5-fold
  cross-validation over the training set only. The official `KDDTest+` set is
  evaluated exactly once, at the very end, as a real held-out check.
- **Reproducible.** One `RANDOM_STATE` in `src/config.py` is threaded through the
  splits, the models and SMOTE. Dependencies are pinned in `requirements.txt`.
- **Sensible metrics.** Classes range from 0.04% to 53% of the data, so accuracy
  is misleading. I track macro-F1 and per-class recall, plus a false-alarm rate
  for the binary case.

## Project layout

```
src/columns.py   schema, categorical list, attack -> family mapping
src/config.py    random seed and CV fold count
src/data.py      load, build targets, split features
src/train.py     pipeline, cross-validation, held-out evaluation
src/eda.py       class distribution and correlation figures
src/explain.py   SHAP feature attribution per class
reports/figs/    generated plots
```

## Data findings

### Severe, multi-level class imbalance

| category | train % | test % | train rows |
|----------|--------:|-------:|-----------:|
| normal   | 53.46   | 43.08  | 67,343 |
| dos      | 36.46   | 33.09  | 45,927 |
| probe    |  9.25   | 10.74  | 11,656 |
| r2l      |  0.79   | 12.80  |    995 |
| u2r      |  0.04   |  0.30  |     52 |

U2R has only 52 rows in 126k. A dummy model that always guesses normal or DoS
already gets around 90% accuracy while catching no rare attacks, which is exactly
why accuracy is the wrong thing to look at here.

### The train to test shift is the real story

R2L goes from 0.79% of training to 12.80% of test (about 16x), and U2R from
0.04% to 0.30%. The test set holds attack variants the model has barely seen, so
cross-validation on the training set and the held-out test measure two different
things. The gap between them is the finding:

| model | CV macro-F1 (train) | test macro-F1 | note |
|-------|--------------------:|--------------:|------|
| logistic regression | 0.698 | **0.603** | the simplest model generalizes best |
| LightGBM            | 0.944 | 0.557 | the CV to test gap is the shift |
| LightGBM + SMOTE    | 0.937 | 0.579 | helps the rare classes, modestly |

Two things worth sitting with:

- LightGBM looks excellent in cross-validation (0.944) and then drops to 0.557 on
  the held-out set. Reporting the CV number on its own would have overstated real
  performance by close to 40 points. This is the whole reason for keeping a test
  set that reflects deployment conditions.
- The plain logistic regression actually wins on test (0.603 vs 0.557). The extra
  capacity let LightGBM memorize patterns specific to the training distribution
  that did not carry over. With a shift like this, the best CV score is not the
  best deployed model.

### Some attacks are easy, some are nearly invisible

DoS reaches an F1 around 0.87 and Probe around 0.73, because they show up as
high-volume, distinctive traffic. R2L and U2R look almost like a normal session
(a single connection, a valid login), so they are both rare and camouflaged.
With LightGBM, 2,738 of the 2,885 R2L attacks were predicted as normal, a recall
of 0.05.

That R2L result is a precision versus recall problem, not a weak model: precision
is 0.97 while recall is 0.05. When the model calls something R2L it is almost
always right, it just almost never dares to. The lever there is threshold or
cost tuning, not more trees.

### Did SMOTE help

A little, and worth being honest about it. SMOTE lifted test macro-F1 from 0.557
to 0.579 and U2R recall from 0.19 to 0.27. Synthetic minority samples cannot
invent the unseen attack patterns in the test set, so it is no silver bullet, but
the rare classes did improve.

### Binary mode

Framing it as normal vs attack is the easy version: ROC-AUC 0.964, a false-alarm
rate of 2.86%, and test macro-F1 of 0.78. Even here CV is 0.999 against a test of
0.78, so the same overfitting and shift gap shows up. The multiclass setup is the
harder and more honest problem, and it is where the rare-class story lives.

### What drives each class (SHAP)

| class | top signals | reads as |
|-------|-------------|----------|
| dos    | count, flag_S0, dst_host_serror_rate | many half-open connections and SYN errors, a flood |
| probe  | src_bytes, serror and rerror rates, service_eco_i | scanning and ping sweeps |
| normal | dst_host_srv_count, src_bytes, service_private | steady service traffic |
| r2l    | protocol_type_tcp, count, src_bytes | weak, application layer, which is why it is hard |
| u2r    | dst_bytes, src_bytes, dst_host_srv_count | content and volume, not a connection pattern |

`flag_S0` (a connection attempted with no reply) and the server error rate
driving the DoS class line up with the classic SYN-flood signature, which is
reassuring. The model is keying on something real rather than an artifact. The
plot is in `reports/figs/shap_global.png`.

### Feature notes

The three categorical columns are protocol_type (3 values), flag (11) and service
(70). One-hot encoding takes the feature count to about 122. There are no
service values in the test set that are missing from train, so unknown-category
handling never actually fires. Several of the `serror_rate` and `srv_` rate
features are strongly correlated with each other (see
`reports/figs/corr_heatmap.png`), so there is room to trim redundancy.

## Where I would take it next

- Tune the decision threshold per class against a cost matrix.
- Add an Optuna hyperparameter search, logged and run on cross-validation.
- Try an anomaly or novelty detection branch for unseen attack families.
- Port the same pipeline to UNSW-NB15, which has more modern attacks.
