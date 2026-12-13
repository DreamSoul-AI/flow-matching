"""Plot saved candidate curves from a T prime probability run."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(run):
    groups = {}
    with (run / "example_curves.csv").open(encoding="utf8") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["model"], row["group"], row.get("outcome", "both_covered"))
            groups.setdefault(key, []).append(row)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
