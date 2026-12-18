"""Build comparison chart + markdown table from results/all_results.csv."""
import sys, os, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["pca_logreg", "pca_svm_rbf", "mlp", "simple_cnn", "resnet18"]

def main(out):
    df = pd.read_csv(os.path.join(out, "all_results.csv"))
    piv = df.pivot(index="dataset", columns="model", values="f1_macro")[[m for m in ORDER if m in df.model.unique()]]
    ax = piv.plot(kind="bar", figsize=(max(7, 1.6 * len(piv)), 4.5)); ax.set_ylabel("macro F1 (test)")
    ax.set_title("Method comparison on every dataset"); plt.xticks(rotation=25, ha="right"); ax.set_ylim(0, 1)
    plt.tight_layout(); plt.savefig(os.path.join(out, "comparison_f1.png"), dpi=140); plt.close()
    with open(os.path.join(out, "results_table.md"), "w") as f:
        f.write(df.round(3).to_markdown(index=False))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../results")
