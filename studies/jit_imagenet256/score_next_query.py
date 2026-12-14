"""Score equal-budget JiT endpoints against paired, higher-resolution continuations."""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sit_imagenet256"))
from evaluate_imagenet import ADM, HASHES, verify


FIXED = "1.0"
POWER = 1_000


def load_evaluator():
    source = ADM / "evaluator.py"
    graph = ADM / "classify_image_graph_def.pb"
    for path in (source, graph):
        verify(path, HASHES[path])
    spec = importlib.util.spec_from_file_location("adm", source)
    adm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adm)
    adm.INCEPTION_V3_PATH = str(graph)
    return adm


def dump(path, rows):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def feature_gap(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.maximum(0, 1 - np.sum(a * b, axis=1)) * POWER


def thumbnails(out, rows, directory, labels):
    size = 144
    images = Image.new("RGB", (156 + 4 * size, 28 + len(rows) * size), "white")
    pen = ImageDraw.Draw(images)
    for i, caption in enumerate(("Uniform Euler", "Calibration choice", "Best after scoring", "Fine Euler reference")):
        pen.text((156 + size * i, 7), caption, fill="#213244")
    with np.load(directory / rows[0]["file"]) as data:
        for i, row in enumerate(rows):
            top = 28 + size * i
            pen.text((8, top + 52), labels[i][1], fill="#213244")
            pen.text((8, top + 72), f"s={row['static_s']:.3f} / {row['oracle_s']:.3f}", fill="#213244")
            for j, key in enumerate((FIXED, row["static_move"], row["oracle_move"], "reference")):
                tile = Image.fromarray(data[key][i]).resize((size, size), Image.Resampling.LANCZOS)
                images.paste(tile, (156 + size * j, top))
    images.save(out / "next_query_examples.png")


def evaluate(directory, manifest):
    adm = load_evaluator()
    tf = adm.tf
    config = tf.ConfigProto(intra_op_parallelism_threads=4, inter_op_parallelism_threads=1, device_count={"GPU": 0})
    results = []
    with tf.Session(graph=tf.Graph(), config=config) as session:
        model = adm.Evaluator(session)
        for case in manifest["runs"]:
            with np.load(directory / case["file"]) as data:
                ref = data["reference"]
                features = {key: session.run(model.pool_features, {model.image_input: data[key].astype(np.float32)})
                            .reshape(len(ref), 2048).astype(float) for key in data.files}
                ref_scores = feature_gap(features["reference_half"], features["reference"]) if "reference_half" in features else None
                for move, plan in case["candidate_plans"].items():
                    distance = feature_gap(features[move], features["reference"])
                    half = feature_gap(features[move], features["reference_half"]) if ref_scores is not None else None
                    image_gap = np.abs(data[move].astype(np.float32) - ref).mean(axis=(1, 2, 3)) / 255
                    for sample, label in enumerate(manifest["labels"]):
                        results.append(dict(seed=case["seed"], split=case["split"], t=case["t"],
                                            label=label[0], sample=sample, move=move, next_t=plan["s"],
                                            total_nfe=plan["total_nfe"], file=case["file"],
                                            feature_gap=distance[sample], pixel_mae=float(image_gap[sample]),
                                            feature_gap_half=float(half[sample]) if half is not None else None,
                                            reference_gap=float(ref_scores[sample]) if ref_scores is not None else None))
            print(f"Scored seed {case['seed']}, t={case['t']}", flush=True)
    return results


def summarize(rows):
    clean = {}
    for row in rows:
        key = row["t"], row["seed"], row["sample"]
        clean.setdefault(key, {})[row["move"]] = row
    phases = sorted(set(t for t, _, _ in clean))
    results, diagnostics = [], []
    for t in phases:
        samples = [sample for (stage, _, _), sample in clean.items() if stage == t]
        calibration = [sample for sample in samples if sample[FIXED]["split"] == "calibration"]
        moves = list(calibration[0])
        static = min(moves, key=lambda move: np.mean([row[move]["feature_gap"] for row in calibration]))
        static_half = min(moves, key=lambda move: np.mean([row[move]["feature_gap_half"] for row in calibration]))
        for sample in samples:
            base = sample[FIXED]
            oracle_move = min(moves, key=lambda move: sample[move]["feature_gap"])
            forward_move = min((m for m in moves if float(m) > 0), key=lambda move: sample[move]["feature_gap"])
            oracle = sample[oracle_move]
            selected = sample[static]
            results.append(dict(t=t, seed=base["seed"], split=base["split"], sample=base["sample"],
                                label=base["label"], file=base["file"], fixed_s=base["next_t"],
                                static_s=selected["next_t"], static_move=static, oracle_move=oracle_move,
                                oracle_s=oracle["next_t"], forward_oracle_move=forward_move,
                                uniform=base["feature_gap"], static=selected["feature_gap"],
                                oracle=oracle["feature_gap"], forward_oracle=sample[forward_move]["feature_gap"],
                                uniform_pixel_mae=base["pixel_mae"], static_pixel_mae=selected["pixel_mae"],
                                oracle_pixel_mae=oracle["pixel_mae"]))
        agreement = sum(min(moves, key=lambda m: sample[m]["feature_gap"]) ==
                        min(moves, key=lambda m: sample[m]["feature_gap_half"]) for sample in calibration)
        diagnostics.append(dict(t=t, calibration_best=static, calibration_best_half_reference=static_half,
                                n=len(calibration), oracle_agreement=agreement,
                                reference_gap=np.mean([r[FIXED]["reference_gap"] for r in calibration])))
    return results, diagnostics


def aggregate(rows):
    results = []
    for t in sorted({row["t"] for row in rows}):
        test = [row for row in rows if row["split"] == "holdout" and row["t"] == t]
        for seed in (None, *sorted({row["seed"] for row in test})):
            data = [row for row in test if seed is None or row["seed"] == seed]
            base = np.asarray([r["uniform"] for r in data])
            for method in ("static", "forward_oracle", "oracle"):
                score = np.asarray([r[method] for r in data])
                results.append(dict(t=t, test_seed=seed, n=len(data), method=method,
                                    chosen_static_s=data[0]["static_s"], uniform_mean=float(base.mean()),
                                    score_mean=float(score.mean()), delta=float((score-base).mean()),
                                    relative_reduction=float(1 - score.mean() / base.mean()),
                                    better=int((score < base - 1e-8).sum()),
                                    worse=int((score > base + 1e-8).sum())))
    return results


def run(args):
    manifest = json.loads((args.generation / "metadata.json").read_text(encoding="utf8"))
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = evaluate(args.generation, manifest)
    tests, convergence = summarize(metrics)
    dump(args.out / "candidate_metrics.csv", metrics)
    dump(args.out / "paired_results.csv", tests)
    dump(args.out / "budget_summary.csv", aggregate(tests))
    dump(args.out / "reference_resolution.csv", convergence)
    test_seed = min(r["seed"] for r in tests if r["split"] == "holdout")
    thumbnails(args.out, [r for r in tests if r["seed"] == test_seed and r["t"] == .5],
               args.generation, manifest["labels"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--generation", type=Path, required=True)
    run(parser.parse_args())
