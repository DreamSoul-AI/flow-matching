"""Score fixed-tail rollback, checkpoint restore and forward controls at equal NFE."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from score_next_query import dump, evaluate


def compare(measurements, manifest):
    entries = {entry["file"]: entry for entry in manifest["runs"]}
    baselines = {(row["file"], row["sample"]): row for row in measurements if row["move"] == "uniform"}
    rows = []
    for row in measurements:
        case = entries[row["file"]]
        plan = case["candidate_plans"][row["move"]]
        sample = row["sample"]
        uniform = baselines[row["file"], sample]
        rows.append(dict(**row, cfg=case["cfg"], rejoin=case["rejoin"], future_nfe=plan["future_nfe"],
                         delta_vs_uniform=row["feature_gap"] - uniform["feature_gap"],
                         pixel_delta=row["pixel_mae"] - uniform["pixel_mae"],
                         rejoin_mae=plan["rejoin_mae"][sample], speed_diff=plan["speed_diff"][sample]))
    return rows


def summarize(rows):
    results = []
    test = [row for row in rows if row["split"] == "holdout"]
    groups = sorted({(row["cfg"], row["t"], row["move"]) for row in test})
    for cfg, t, move in groups:
        selected = [row for row in test if (row["cfg"], row["t"], row["move"]) == (cfg, t, move)]
        fixed = [row["feature_gap"] for row in test if (row["cfg"], row["t"], row["move"]) == (cfg, t, "uniform")]
        for seed in (None, *sorted({row["seed"] for row in selected})):
            subset = [row for row in selected if seed is None or row["seed"] == seed]
            base_mean = np.mean([row["feature_gap"]-row["delta_vs_uniform"] for row in subset])
            if seed is None:
                np.testing.assert_allclose(base_mean, np.mean(fixed))
            delta = np.array([row["delta_vs_uniform"] for row in subset])
            results.append(dict(cfg=cfg, t=t, move=move, seed=seed, n=len(subset), uniform_mean=base_mean,
                                delta=delta.mean(), relative_change=delta.mean()/base_mean,
                                better=int((delta < -1e-8).sum()), worse=int((delta > 1e-8).sum()),
                                rejoin_mae=np.mean([row["rejoin_mae"] for row in subset]),
                                speed_diff=np.mean([row["speed_diff"] for row in subset])))
    return results


def examples(out, directory, manifest, rows):
    picks = [row for row in rows if row["cfg"] == 1 and row["t"] == .5 and row["move"] == "reverse"
             and row["seed"] == 169301]
    side, tile, top = 140, 132, 24
    sheet = Image.new("RGB", (side + 5 * tile, top + len(picks) * tile), "white")
    draw = ImageDraw.Draw(sheet)
    keys = ("uniform", "short_forward", "reverse", "restore", "reference")
    for j, caption in enumerate(("Uniform Euler", "Short forward", "Negative Euler", "Restore checkpoint", "Fine reference")):
        draw.text((side+j*tile, 6), caption, fill="#213244")
    with np.load(directory / picks[0]["file"]) as data:
        for i, row in enumerate(picks):
            label = manifest["labels"][row["sample"]][1]
            draw.text((6, top+i*tile+35), label, fill="#213244")
            draw.text((6, top+i*tile+55), f"Reverse delta {row['delta_vs_uniform']:+.2f}", fill="#213244")
            for j, method in enumerate(keys):
                image = Image.fromarray(data[method][row["sample"]]).resize((tile, tile), Image.Resampling.LANCZOS)
                sheet.paste(image, (side+j*tile, top+i*tile))
    sheet.save(out / "base_backtrack_examples.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--generation", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.generation / "metadata.json").read_text(encoding="utf8"))
    args.out.mkdir(parents=True, exist_ok=False)
    rows = compare(evaluate(args.generation, manifest), manifest)
    dump(args.out / "base_backtrack_pairs.csv", rows)
    dump(args.out / "base_backtrack_summary.csv", summarize(rows))
    if any(row["cfg"] == 1 for row in rows):
        examples(args.out, args.generation, manifest, rows)


if __name__ == "__main__":
    main()
