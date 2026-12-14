"""Plot saved candidate curves from a T prime probability run."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_examples(path):
    groups = {}
    with path.open(encoding="utf8") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["model"], row["group"], row.get("outcome", "both_covered"))
            groups.setdefault(key, []).append(row)
    return groups


def main(run):
    groups = read_examples(run / "example_curves.csv")
    examples = {}
    for name, outcome in (("ring", "both_covered"), ("eight_modes", "both_covered"),
                          ("grid9", "branch_missed"), ("ring", "branch_missed")):
        for key, values in groups.items():
            if (key[0], key[2], key[3]) == (name, "model_output", outcome):
                examples[key[0], key[3]] = (key, values)
                break
    for key, values in groups.items():
        if len(examples) >= 4:
            break
        examples.setdefault((key[0], key[3]), (key, values))
    shown = list(examples.values())[:4]
    cols = 2 if len(shown) > 2 else 1
    nrows = (len(shown) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(5.8 * cols, 3 * nrows), squeeze=False, layout="constrained")
    for ax, (key, rows) in zip(axes.flat, shown):
        name, model, group, outcome = key
        reference = np.array([float(row["oracle_mass_64"]) for row in rows[::2]])
        coarse = np.array([float(row["model_mass_64"]) for row in rows[::2]])
        fine = np.array([float(row["mass_128"]) for row in rows])
        ax.stairs(reference * len(reference), np.linspace(0, 1, len(reference) + 1),
                  color="#333840", lw=1.3, label="Oracle")
        ax.stairs(coarse * len(coarse), np.linspace(0, 1, len(coarse) + 1),
                  color="#0d6b58", lw=1.4, alpha=.8, label="Model, 64 intervals")
        ax.plot([float(row["time"]) for row in rows], fine * len(fine), color="#e05a34", lw=1.1,
                label="Same model, 128 intervals")
        outcome_text = "Branches covered" if outcome == "both_covered" else "At least one branch missed"
        ax.set(xlim=(0, 1), xlabel="Candidate time", ylabel="Probability density",
               title=f"{name.replace('_', ' ').title()} · {model}\n{outcome_text}")
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(shown):]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="upper center", fontsize=8, ncols=3)
    fig.savefig(run / "posterior_examples.png", dpi=170)
    plt.close(fig)


def overview(curves, metrics, output):
    examples = read_examples(curves)
    with metrics.open(encoding="utf8") as handle:
        recorded = [row for row in csv.DictReader(handle) if row["group"] == "model_output"]
    datasets = {
        "ring": "Ring", "two_rings": "Two rings", "ellipse": "Ellipse",
        "unequal_pair": "Unequal pair", "eight_modes": "Eight modes", "grid9": "Grid 3×3",
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, layout="constrained")
    fig.suptitle("Candidate T′ on six 2D datasets", fontsize=17, fontweight="semibold")
    edges = np.linspace(0, 1, 65)
    for ax, (name, label) in zip(axes.flat, datasets.items()):
        choices = [key for key in examples if key[0] == name and key[2] == "model_output"]
        key = min(choices, key=lambda key: (key[3] != "both_covered", int(key[1])))
        points = examples[key][::2]
        oracle = np.array([float(row["oracle_mass_64"]) for row in points])
        learned = np.array([float(row["model_mass_64"]) for row in points])
        np.testing.assert_allclose(oracle.sum(), 1, atol=2e-6)
        np.testing.assert_allclose(learned.sum() + float(points[0]["no_match_64"]), 1, atol=2e-6)
        ax.stairs(oracle * 64, edges, fill=True, color="#424d67", alpha=.24)
        ax.stairs(oracle * 64, edges, color="#424d67", label="Oracle", linewidth=1.4)
        ax.stairs(learned * 64, edges, color="#007d70", label="Learned curve", linewidth=1.7)
        trials = [row for row in recorded if row["dataset"] == name]
        n_miss = sum(int(row["n_missing"]) for row in trials)
        n_total = sum(int(row["n"]) for row in trials)
        outcome = "All peaks found" if key[3] == "both_covered" else "Peak missed"
        ax.set_title(f"{label} · {key[1]}\n{outcome}  |  {n_miss / n_total:.0%} no match overall", fontsize=10)
        ax.set(xlim=(0, 1), ylim=(0, None), xticks=(0, .25, .5, .75, 1))
        ax.grid(axis="y", alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.supxlabel("Candidate T′")
    fig.supylabel("Probability density")
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--overview", type=Path, metavar="OUTPUT_PNG")
    parser.add_argument("--metrics", type=Path, help="Published metrics.csv for the six-dataset overview")
    args = parser.parse_args()
    if args.overview:
        overview(args.run / "example_curves.csv", args.metrics or args.run / "metrics.csv", args.overview)
    else:
        main(args.run)
