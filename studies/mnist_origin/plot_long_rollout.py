"""Plot the measured MNIST MMD and endpoint variance by number of model calls."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    with (folder / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    styles = (
        ("euler", "Euler", "#3e5481"),
        ("fixed", "Fixed initial noise", "#b8532c"),
        ("fixed_clipped_feedback", "Fixed initial noise, clipped feedback", "#307768"),
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
    for method, label, color in styles:
        subset = [r for r in rows if r["method"] == method]
        budgets = [int(r["budget"]) for r in subset]
        left.plot(budgets, [float(r["raw"]) for r in subset], "o-", color=color, label=label)
        left.plot(budgets, [float(r["clip"]) for r in subset], "o--", color=color, alpha=.6)
        right.plot(budgets, [float(r["variance_ratio"]) for r in subset], "o-", color=color)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(budgets, list(map(str,budgets)))
        ax.set_xlabel("Model evaluations")
        ax.grid(alpha=.2)
    left.set_ylabel("Pixel MMD² × 1000")
    left.set_title("Solid = raw  |  dashed = final image clipped", fontsize=10)
    left.legend(frameon=False, fontsize=8)
    right.axhline(1, color="#555", linewidth=1, linestyle=":")
    right.set_ylabel("Pixel variance / real image variance")
    right.set_title("Before final image clipping", fontsize=10)
    fig.savefig(folder / "stability.png", dpi=160)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
