"""Probe the first choice of query time from paired frozen JiT states."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from preview_endpoints import as_image, CHECKPOINT_SHA, GRID, LABELS, load_model, predict_endpoint, SEED


CFG = 3
FLOOR = .05
ANCHORS = (8, 16, 24)
OFFSETS = (1., -1., .5, 2., 4.)
SEEDS = (SEED, SEED + 1, SEED + 2)
REFERENCE_FACTOR = 4


def step(state, endpoint, t, following):
    return state + (endpoint - state) / ((1 / (following - t)) * max(1 - t, FLOOR))


@torch.inference_mode()
def tail(model, labels, state, endpoint, given_t, times, cfg=CFG):
    previous = given_t
    calls = 0
    for t in times:
        state = step(state, endpoint, previous, t)
        endpoint, cost = predict_endpoint(model, state, labels, t, cfg)
        calls += cost
        previous = t
    final = step(state, endpoint, previous, 1.)
    assert torch.isfinite(final).all()
    return as_image(final), calls


@torch.inference_mode()
def baseline(model, labels, seed, cfg=CFG, anchors=ANCHORS):
    state = torch.randn((len(labels), 3, 256, 256), generator=torch.Generator().manual_seed(seed)).cuda()
    snapshots, calls = {}, 0
    for i, t in enumerate(GRID):
        endpoint, cost = predict_endpoint(model, state, labels, t, cfg)
        calls += cost
        if i in anchors:
            snapshots[i] = state.clone(), endpoint.clone(), calls
        state = step(state, endpoint, t, (i + 1) / len(GRID))
    assert calls == (len(GRID) if cfg == 1 else 60)
    return snapshots, as_image(state), calls


def validate_cached_start(preview, cached, snapshots, original):
    manifest = json.loads((preview / "meta.json").read_text(encoding="utf8"))
    assert manifest["seed"] == SEED and manifest["queries"] == list(GRID)
    assert manifest["cfg_nfe"]["3"] == 60 and manifest["weight_sha256"] == CHECKPOINT_SHA
    assert manifest["classes"] == [list(label) for label in LABELS]
    endpoint = np.load(preview / "endpoint_cfg3.npy", mmap_mode="r")
    with np.load(cached) as archive:
        np.testing.assert_array_equal(archive["initial"], np.load(preview / "initial.npy"))
        np.testing.assert_array_equal(archive["current_t"], GRID)
        states = archive["cfg3"]
    for i, (state, predicted, calls) in snapshots.items():
        np.testing.assert_allclose(states[i], state.cpu().numpy(), atol=1e-6, rtol=0)
        np.testing.assert_array_equal(endpoint[i], predicted.cpu().numpy())
        assert calls == sum(2 if .1 < t < 1 else 1 for t in GRID[:i + 1])
    np.testing.assert_array_equal(np.load(preview / "final_cfg3.npy"), original)


@torch.inference_mode()
def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    model, model_code_sha = load_model(args.checkpoint_dir)
    labels = torch.tensor([value for value, _ in LABELS], device="cuda")
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = []
    for seed in SEEDS:
        snapshots, original, calls = baseline(model, labels, seed)
        if seed == SEED:
            validate_cached_start(args.preview, args.states, snapshots, original)
        for index in ANCHORS:
            state, endpoint, used = snapshots[index]
            t = GRID[index]
            remaining = len(GRID) - index - 1
            inferred = (state - t * endpoint) / (1 - t)
            completed, plans = {}, {}
            for move in OFFSETS:
                s = t + move / len(GRID)
                reconstructed = (1 - s) * inferred + s * endpoint
                torch.testing.assert_close(reconstructed, step(state, endpoint, t, s), atol=8e-6, rtol=1e-5)
                times = tuple(np.linspace(s, 1., remaining, endpoint=False))
                if move == 1.:
                    assert times == GRID[index + 1:]
                picture, future = tail(model, labels, state, endpoint, t, times)
                assert used + future == calls and future == 2 * remaining
                if move == 1.:
                    np.testing.assert_array_equal(picture, original)
                completed[str(move)] = picture
                plans[str(move)] = dict(s=s, query_grid=times, future_nfe=future, total_nfe=calls)
            ref_times = tuple(np.linspace(t, 1., (remaining + 1) * REFERENCE_FACTOR, endpoint=False)[1:])
            reference, diagnostics = tail(model, labels, state, endpoint, t, ref_times)
            completed["reference"] = reference
            if seed == SEED:
                check_times = tuple(np.linspace(t, 1., (remaining + 1) * 2, endpoint=False)[1:])
                reference_half, half_calls = tail(model, labels, state, endpoint, t, check_times)
                completed["reference_half"] = reference_half
            else:
                half_calls = None
            file = f"seed-{seed}-step-{index}.npz"
            np.savez(args.out / file, **completed)
            metadata.append(dict(seed=seed, split="calibration" if seed == SEED else "holdout", t=t,
                                 used_nfe=used, remaining_queries=remaining, candidate_plans=plans,
                                 reference_future_nfe=diagnostics, reference_half_future_nfe=half_calls, file=file))
            print(f"seed={seed} t={t} remaining_queries={remaining} Euler pixel replay passed", flush=True)
    (args.out / "metadata.json").write_text(json.dumps(dict(weight_sha256=CHECKPOINT_SHA, code_sha=model_code_sha,
                                                           cfg=CFG, floor=FLOOR, labels=LABELS, runs=metadata,
                                                           seconds=perf_counter() - started), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    run(parser.parse_args())
