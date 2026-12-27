def plot(out, summary, methods, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    labels = ["No prior", "All 20", "Random", "Similarity", "Median", "Hybrid"]
    colors = ["#777777", "#c04b32", "#a37518", "#2972b5", "#8764b9", "#007963"]
    for ax, metric, title in zip(axes, ["kl", "accuracy", "ms"],
                                 ["KL from MCMC (nats)", "Accuracy (%)", "Time per draw (ms)"]):
        for method, label, color in zip(methods, labels, colors):
            group = [r for r in summary if r["method"] == method]
            ax.plot([100*r["noise"] for r in group],
                    [r[metric]*(100 if metric=="accuracy" else 1) for r in group],
                    "o--" if method in ("none","random") else "o-", color=color,
                    lw=2.5 if method=="hybrid" else 1.5, ms=4, label=label)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Flipped tasks (%)")
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"MT-ICL   /   Prior selection under label reversal   ·   K = {k}", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=[0,.09,1,.97])
    fig.savefig(out / "robustness.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    import csv
    import sys
    from pathlib import Path

    out = Path(sys.argv[1])
    with (out / "summary.csv").open(encoding="utf-8") as f:
        rows = [{key: value if key == "method" else float(value)
                 for key, value in row.items()} for row in csv.DictReader(f)]
    methods = list(dict.fromkeys(row["method"] for row in rows))
    k = int(next(row["kept"] for row in rows if row["method"] == "hybrid"))
    plot(out, rows, methods, k)
