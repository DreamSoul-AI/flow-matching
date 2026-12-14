"""Score a far JiT query and separate information gain from its opportunity cost."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from score_next_query import dump, evaluate


def compare(measurements):
    samples = {}
    for row in measurements:
        samples.setdefault((row["seed"], row["sample"]), {})[row["move"]] = row
    rows = []
    for options in samples.values():
        baseline = options["uniform"]["feature_gap"]
        for name, row in options.items():
            score = row["feature_gap"]
            near_match = "near_plain"
            no_memory = name.split("_ema_")[0]
            if "_ema_" in name:
                gain = name.split("_ema_")[1]
                near_match = f"near_plain_ema_{gain}"
            rows.append(dict(**row, delta_uniform=score-baseline,
                             delta_near_matched=score-options[near_match]["feature_gap"],
                             delta_no_memory=score-options[no_memory]["feature_gap"]))
    return samples, rows


def summary(rows):
    results = []
    test = [row for row in rows if row["split"] == "holdout"]
    uniform = np.mean([row["feature_gap"] for row in test if row["move"] == "uniform"])
    for arm in sorted({row["move"] for row in test}):
        batch = [row for row in test if row["move"] == arm]
        for seed in (None, *sorted({row["seed"] for row in batch})):
            data = [row for row in batch if seed is None or row["seed"] == seed]
            deltas = np.asarray([row["delta_uniform"] for row in data])
            base = uniform if seed is None else np.mean([row["feature_gap"] for row in test
                                                        if row["move"] == "uniform" and row["seed"] == seed])
            results.append(dict(arm=arm, seed=seed, n=len(data), uniform_mean=base,
                                gap=np.mean([row["feature_gap"] for row in data]),
                                delta_uniform=deltas.mean(), relative_vs_uniform=deltas.mean()/base,
                                better_than_uniform=int((deltas < -1e-8).sum()),
                                delta_near_matched=np.mean([row["delta_near_matched"] for row in data]),
                                delta_no_memory=np.mean([row["delta_no_memory"] for row in data])))
    return results


def selections(samples):
    cal = [group for group in samples.values() if group["uniform"]["split"] == "calibration"]
    holdout = [group for group in samples.values() if group["uniform"]["split"] == "holdout"]
    keys = list(cal[0])
    families = (("near", [m for m in keys if m.startswith("near_")]),
                ("all_far", [m for m in keys if m.startswith("far_")]),
                ("far_memory", [m for m in keys if "_restore_ema_" in m]),
                ("all", keys))
    locked, oracle = [], []
    for family, arms in families:
        chosen = min(arms, key=lambda arm: np.mean([r[arm]["feature_gap"] for r in cal]))
        check = min(arms, key=lambda arm: np.mean([r[arm]["feature_gap_half"] for r in cal]))
        for row in holdout:
            base = row["uniform"]
            best = min(arms, key=lambda arm: row[arm]["feature_gap"])
            oracle.append(dict(family=family, seed=base["seed"], sample=base["sample"], class_id=base["label"],
                               locked=chosen, reference_64_choice=check, oracle=best, uniform=base["feature_gap"],
                               locked_delta=row[chosen]["feature_gap"]-base["feature_gap"],
                               oracle_delta=row[best]["feature_gap"]-base["feature_gap"]))
        chosen_holdout = [row[chosen]["feature_gap"]-row["uniform"]["feature_gap"] for row in holdout]
        picked = [row for row in oracle if row["family"] == family]
        locked.append(dict(family=family, locked=chosen, reference_64_choice=check,
                           n=len(holdout), locked_delta=np.mean(chosen_holdout),
                           oracle_delta=np.mean([row["oracle_delta"] for row in picked]),
                           locked_better=sum(delta < -1e-8 for delta in chosen_holdout),
                           oracle_better=sum(row["oracle_delta"] < -1e-8 for row in picked)))
    return locked, oracle


def examples(out, directory, manifest):
    example = next(row for row in manifest["runs"] if row["split"] == "holdout")
    cells = (("Probe input at .8", "far_input"), ("Probe prediction", "far_prediction"),
             ("Return via -Euler", "physical_reverse"), ("Restore to .1", "restored"),
             ("Reverse final", "far_0.80_reverse"), ("Probe + EMA final", "far_0.80_restore_ema_0.25"),
             ("Uniform final", "uniform"))
    size, side, top = 124, 132, 25
    sheet = Image.new("RGB", (side + len(cells)*size, top + len(manifest["labels"])*size), "white")
    draw = ImageDraw.Draw(sheet)
    with np.load(directory / example["file"]) as finished, np.load(directory / example["diagnostics"]) as path:
        for c, (caption, key) in enumerate(cells):
            draw.text((side+c*size+2, 6), caption, fill="#223549")
            images = path[key] if key in path.files else finished[key]
            for s, (_, label) in enumerate(manifest["labels"]):
                y = top + s * size
                if c == 0:
                    draw.text((5, y+size//2), label, fill="#223549")
                tile = Image.fromarray(images[s]).resize((size, size), Image.Resampling.LANCZOS)
                sheet.paste(tile, (side+c*size, y))
    sheet.save(out / "far_probe_examples.png")


def run(args):
    manifest = json.loads((args.generation / "metadata.json").read_text(encoding="utf8"))
    args.out.mkdir(parents=True, exist_ok=False)
    samples, rows = compare(evaluate(args.generation, manifest))
    locked, oracle = selections(samples)
    dump(args.out / "probe_pairs.csv", rows)
    dump(args.out / "probe_summary.csv", summary(rows))
    dump(args.out / "probe_locked.csv", locked)
    dump(args.out / "probe_oracle.csv", oracle)
    examples(args.out, args.generation, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--generation", type=Path, required=True)
    run(parser.parse_args())
