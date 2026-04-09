"""Quick EDA: class distribution + correlations -> reports/figs/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import data

FIGS = Path(__file__).resolve().parents[1] / "reports" / "figs"


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    df = data.add_targets(data.load("train"))

    print("shape:", df.shape)
    print("\nattack categories:")
    print(df["category"].value_counts().to_string())
    print("\nbinary balance:")
    print(df["is_attack"].value_counts(normalize=True).round(4).to_string())

    # category counts
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x="category", order=df["category"].value_counts().index)
    plt.title("NSL-KDD train: attack category distribution")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(FIGS / "category_dist.png", dpi=120)
    plt.close()

    # numeric correlation heatmap
    num = df.select_dtypes("number").drop(columns=["is_attack"], errors="ignore")
    plt.figure(figsize=(14, 12))
    sns.heatmap(num.corr(), cmap="coolwarm", center=0, square=True)
    plt.title("Numeric feature correlations")
    plt.tight_layout()
    plt.savefig(FIGS / "corr_heatmap.png", dpi=110)
    plt.close()

    print("\nsaved figs to", FIGS)


if __name__ == "__main__":
    main()
