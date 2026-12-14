"""Apply the frozen Predict-T regressor to MNIST endpoint outputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from plot_timeprime_reference import geometry, IMAGE_SEED, NOISE_SEED, RADIUS
from predict_mix_time import describe, MODEL_SEEDS, time_regressor
from time_branches import load_models, predict
from train import images


COUNT = 512
GRID = 32
SNAPSHOTS = (8, 16, 28)
ORIGIN_SEED = 169200


def load_clocks(directory):
    clocks = []
    for seed in MODEL_SEEDS:
        file = directory / f"with_x0-{seed}.pt"
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        assert checkpoint["target"] == "true_mix_t"
        center, scale = checkpoint["center"], checkpoint["scale"]
        model = time_regressor(len(center)).eval()
        model.load_state_dict(checkpoint["weights"])
        clocks.append((seed, model, center, scale, hashlib.sha256(file.read_bytes()).hexdigest()))
    return clocks


def read(clocks, value, origin):
    _, features, _ = describe(value, origin)
    return [model((features - center) / scale) for _, model, center, scale, _ in clocks]


def compare(rows, clocks, model, query, group, origin, state, output, target=None):
    current = read(clocks, state, origin)
    scores = read(clocks, output, origin)
    half = read(clocks, torch.lerp(origin, output, .5), origin)
    targets = read(clocks, torch.lerp(origin, target, .5), origin) if target is not None else None
    if target is not None:
        clean = read(clocks, target, origin)
        values = geometry(*(part.numpy().astype(float) for part in (origin, target, output)))
        nearest, distance = map(torch.from_numpy, values[2:4])
    for i, (clock_seed, *_rest) in enumerate(clocks):
        now, score, remix = current[i], scores[i], half[i]
        lo, median, hi = map(float, score.quantile(torch.tensor([.1, .5, .9])))
        row = dict(group=group, model=model, clock=clock_seed, query=query, n=len(score),
                   state_median=float(now.median()), output_p10=lo, output_median=median, output_p90=hi,
                   remix_half_consistency_mae=float((remix - .5 * score).abs().mean()))
        if target is not None:
            row.update(known_control_half_mae=float((targets[i] - .5).abs().mean()),
                       known_clean_median=float(clean[i].median()), example_clean_score=float(clean[i][0]),
                       nearest_median=float(nearest.median()), residual_median=float(distance.median()),
                       path_match_fraction=float((distance <= RADIUS).double().mean()),
                       score_nearest_mae=float((score - nearest).abs().mean()),
                       example_score=float(score[0]), example_nearest=float(nearest[0]),
                       example_residual=float(distance[0]))
        rows.append(row)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    data, digest = images("t10k")
    assert json.loads((args.prior / "eval.json").read_text())["test_sha256"] == digest
    ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(IMAGE_SEED))[:COUNT]
    image = data[ids]
    paired = torch.randn(image.shape, generator=torch.Generator().manual_seed(NOISE_SEED))
    generated = torch.randn(image.shape, generator=torch.Generator().manual_seed(ORIGIN_SEED))
    clocks = load_clocks(args.clocks)
    rows = []
    for seed, net, calls in load_models(args.weights, args.prior):
        state = generated
        for i in range(GRID):
            t = i / GRID
            output = predict(net, state, t)
            if i in SNAPSHOTS:
                compare(rows, clocks, seed, t, "euler", generated, state, output)
            state = state + (output - state) / (GRID - i)
        assert calls == [i / GRID for i in range(GRID)]
        for i in SNAPSHOTS:
            t = i / GRID
            state = torch.lerp(paired, image, t)
            output = predict(net, state, t)
            compare(rows, clocks, seed, t, "known_pair", paired, state, output, image)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "location.csv").open("w", encoding="utf8", newline="") as handle:
        columns = tuple(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(weights=str(args.weights), prior=str(args.prior), clocks=str(args.clocks), dataset_sha256=digest,
                clock_sha256={seed: fingerprint for seed, _, _, _, fingerprint in clocks}, size=COUNT,
                query_steps=SNAPSHOTS, euler_calls=GRID, origin_seed=ORIGIN_SEED, paired_image_seed=IMAGE_SEED,
                paired_noise_seed=NOISE_SEED, example_image_id=int(ids[0]), threads=torch.get_num_threads())
    (args.out / "location_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path(".tmp/mnist-origin-v1"))
    parser.add_argument("--clocks", type=Path, default=Path(".tmp/mnist-predict-mix-time-169000"))
    run(parser.parse_args())
