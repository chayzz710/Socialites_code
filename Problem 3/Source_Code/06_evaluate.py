"""STEP 6 - Compare all methods on the held-out 5% links (+ equal number of non-edges).

Metrics: AUC-ROC, Average Precision, Precision@k (k in config + R=#positives), Hits@k.
Outputs: Visualizations/{results_all_seeds.csv, results_summary.csv, results_table.md, roc_curves.png,
         pr_curves.png, metrics_bar.png}
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve

from common import base_parser, evaluate_scores, load_config, rpath, seed_dir, seeds_from

NICE = {"common_neighbours": "Common Neighbours", "adamic_adar": "Adamic-Adar", "katz": "Katz",
        "gnn_gcn": "GCN + MLP", "gnn_gat": "GAT + MLP"}


def main():
    ap = base_parser("Evaluate")
    args = ap.parse_args()
    cfg = load_config(args.config)
    viz = rpath(cfg, "viz_dir"); viz.mkdir(parents=True, exist_ok=True)
    rows, first = [], None
    for seed in seeds_from(cfg, args):
        out = seed_dir(cfg, seed)
        if not (out / "split.npz").exists():
            continue
        y = np.load(out / "split.npz")["test_labels"]
        for f in sorted(out.glob("scores_*.npy")):
            name = f.stem.replace("scores_", "")
            s = np.load(f)
            rows.append({"seed": seed, "method": NICE.get(name, name), **evaluate_scores(y, s, cfg, seed)})
        first = first or (seed, y, out)
    df = pd.DataFrame(rows)
    df.to_csv(viz / "results_all_seeds.csv", index=False)
    metrics = [c for c in df.columns if c not in ("seed", "method")]
    g = df.groupby("method")[metrics]
    mean, std = g.mean(), g.std(ddof=0).fillna(0)
    summ = mean.copy()
    for c in metrics:
        summ[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[c], std[c])]
    mean.join(std, rsuffix="_std").to_csv(viz / "results_summary.csv")
    with open(viz / "results_table.md", "w") as fh:
        fh.write(f"Mean ± std over seeds {sorted(df.seed.unique().tolist())}\n\n" + summ.to_markdown() + "\n")
    print(summ.to_string())

    # ROC / PR curves (first seed)
    seed, y, out = first
    for kind, fn in (("roc", roc_curve), ("pr", precision_recall_curve)):
        plt.figure(figsize=(6, 5))
        for f in sorted(out.glob("scores_*.npy")):
            s = np.load(f); name = NICE.get(f.stem[7:], f.stem[7:])
            a, b, _ = fn(y, s)
            plt.plot(a, b, label=name) if kind == "roc" else plt.plot(b, a, label=name)
        if kind == "roc":
            plt.plot([0, 1], [0, 1], "k--", lw=0.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
        else:
            plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title(f"{kind.upper()} curves, seed {seed}"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(viz / f"{kind}_curves.png", dpi=150); plt.close()

    # bar chart with error bars for AUC / AP / Precision@R
    show = [m for m in ("auc", "ap", "precision@R") if m in metrics]
    ax = mean[show].plot.bar(yerr=std[show], figsize=(8, 5), capsize=3, rot=20)
    ax.set_ylabel("score"); ax.set_title("Link prediction performance (mean ± std over seeds)"); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(viz / "metrics_bar.png", dpi=150); plt.close()
    print("saved results + plots to", viz)


if __name__ == "__main__":
    main()
