"""SHAP explainability: which features drive each attack family.

Why this matters for an IDS: a black-box "attack" flag is hard to action. SHAP
shows WHICH signals pushed a prediction, so an analyst can trust/triage it and
you can sanity-check the model isn't keying on something spurious.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier
import shap

import data
from config import RANDOM_STATE

FIGS = Path(__file__).resolve().parents[1] / "reports" / "figs"


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    train = data.add_targets(data.load("train"))
    Xtr, ytr = data.split_xy(train, "category")
    num, cat = data.feature_lists(Xtr)

    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    pre.set_output(transform="pandas")
    Xt = pre.fit_transform(Xtr)

    clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=64,
                         class_weight="balanced", n_jobs=-1, verbose=-1,
                         random_state=RANDOM_STATE)
    clf.fit(Xt, ytr)

    # sample for speed; TreeExplainer is exact but big data is slow to plot
    sample = Xt.sample(min(4000, len(Xt)), random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(sample)  # 3D array: (n_samples, n_features, n_classes)
    classes = list(clf.classes_)
    # split the 3D array into one (n_samples, n_features) matrix per class
    sv_per_class = [sv[:, :, i] for i in range(sv.shape[2])]

    shap.summary_plot(sv_per_class, sample, class_names=classes, plot_type="bar",
                      max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(FIGS / "shap_global.png", dpi=120, bbox_inches="tight")
    plt.close()

    # text: top-5 features per class
    print("Top features per attack class (mean |SHAP|):")
    for i, c in enumerate(classes):
        imp = np.abs(sv_per_class[i]).mean(axis=0)
        order = np.argsort(imp)[::-1][:5]
        feats = [sample.columns[j].replace("num__", "").replace("cat__", "")
                 for j in order]
        print(f"  {c:8s}: {', '.join(feats)}")
    print("\nsaved", FIGS / "shap_global.png")


if __name__ == "__main__":
    main()
