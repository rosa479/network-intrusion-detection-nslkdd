"""Train + evaluate NSL-KDD intrusion classifier.

Methodology notes:
  * Model choice and settings are judged on stratified k-fold CV over the train
    set only. The official test set is evaluated once, at the end, as a real
    held-out check. We never select on test.
  * All preprocessing (scaling, one-hot, optional SMOTE) lives inside the
    pipeline, so it is re-fit on each CV training fold. No statistic from the
    validation fold or the test set leaks into training.
  * SMOTE (optional) is an imblearn pipeline step, so it resamples only the
    training fold, never the fold we score on. Resampling outside CV is a common
    leakage bug; this avoids it.
  * One fixed RANDOM_STATE everywhere keeps runs reproducible.

Usage:
    python src/train.py --target category            # 5-class, lightgbm (default)
    python src/train.py --target is_attack           # binary normal vs attack
    python src/train.py --model logreg               # baseline
    python src/train.py --smote                      # add SMOTE oversampling
    python src/train.py --no-cv                       # skip CV (just fit + test)
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import data
from config import CV_FOLDS, RANDOM_STATE

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def build_pipeline(name, num, cat, use_smote):
    """Build a leakage-safe pipeline: preprocess -> [SMOTE] -> classifier."""
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    pre.set_output(transform="pandas")  # keep feature names -> no LightGBM warning

    if name == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                                 n_jobs=-1, random_state=RANDOM_STATE)
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier
        # class_weight balanced => model already cost-sensitive to rare attacks.
        clf = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=64,
                             class_weight="balanced", n_jobs=-1, verbose=-1,
                             random_state=RANDOM_STATE)
    else:
        raise ValueError(name)

    steps = [("pre", pre)]
    if use_smote:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)))
        steps.append(("clf", clf))
        return ImbPipeline(steps)

    from sklearn.pipeline import Pipeline
    steps.append(("clf", clf))
    return Pipeline(steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="category", choices=["category", "is_attack"])
    ap.add_argument("--model", default="lightgbm", choices=["lightgbm", "logreg"])
    ap.add_argument("--smote", action="store_true", help="add SMOTE oversampling")
    ap.add_argument("--no-cv", dest="cv", action="store_false", help="skip CV")
    args = ap.parse_args()

    train = data.add_targets(data.load("train"))
    test = data.add_targets(data.load("test"))
    Xtr, ytr = data.split_xy(train, args.target)
    Xte, yte = data.split_xy(test, args.target)
    num, cat = data.feature_lists(Xtr)

    tag = f"{args.model}{'+smote' if args.smote else ''} / {args.target}"
    print(f"=== {tag} ===")
    print(f"train {Xtr.shape}  test {Xte.shape}")
    print("train class balance:")
    print(ytr.value_counts(normalize=True).round(4).to_string(), "\n")

    pipe = build_pipeline(args.model, num, cat, args.smote)

    # --- model selection: CV on TRAIN only ---
    if args.cv:
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                              random_state=RANDOM_STATE)
        scores = cross_val_score(pipe, Xtr, ytr, cv=skf, scoring="f1_macro",
                                 n_jobs=-1)
        print(f"CV macro-F1 (train, {CV_FOLDS}-fold): "
              f"{scores.mean():.4f} +/- {scores.std():.4f}")

    # --- final fit + ONE held-out test evaluation ---
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    test_f1 = f1_score(yte, pred, average="macro")
    print(f"\nTEST macro-F1 (held-out): {test_f1:.4f}")
    if args.cv:
        print("  -> gap vs CV = generalization under train/test distribution shift")
    print("\n" + classification_report(yte, pred, digits=4, zero_division=0))

    if args.target == "is_attack":
        proba = pipe.predict_proba(Xte)[:, 1]
        tn = ((yte == 0) & (pred == 0)).sum()
        fp = ((yte == 0) & (pred == 1)).sum()
        print("ROC-AUC:", round(roc_auc_score(yte, proba), 4))
        print("false alarm rate (FPR):", round(fp / (fp + tn), 4))

    labels = sorted(yte.unique())
    print("\nconfusion matrix (rows=true, cols=pred):", labels)
    print(confusion_matrix(yte, pred, labels=labels))

    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"preds_{args.model}{'_smote' if args.smote else ''}_{args.target}.csv"
    pd.DataFrame({"true": yte, "pred": pred}).to_csv(out, index=False)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
