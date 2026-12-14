"""Replace one JiT Euler query, followed by the exact original forward grid."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from next_query_budget import ANCHORS, SEEDS, FLOOR, baseline, step, tail
from preview_endpoints import as_image, CHECKPOINT_SHA, GRID, LABELS, load_model, predict_endpoint, SEED


ARMS = {"uniform": 1., "short_forward": .5, "reverse": -1., "restore": -1.}
REFERENCE_FACTOR = 4


@torch.inference_mode()
def branch(model, labels, state, endpoint, t, s, rejoin, remaining, cfg, resume_state=None):
    state_s = step(state, endpoint, t, s) if resume_state is None else resume_state
    output_s, first_cost = predict_endpoint(model, state_s, labels, s, cfg)
    state_r = step(state_s, output_s, s, rejoin)
    output_r, rejoin_cost = predict_endpoint(model, state_r, labels, rejoin, cfg)
    picture, tail_cost = tail(model, labels, state_r, output_r, rejoin, remaining, cfg)
    local_velocity = (output_s - state_s) / max(1 - s, FLOOR)
    return picture, first_cost + rejoin_cost + tail_cost, state_r, local_velocity


@torch.inference_mode()
def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    model, implementation = load_model(args.checkpoint_dir)
    labels = torch.tensor([value for value, _ in LABELS], device="cuda")
    args.out.mkdir(parents=True, exist_ok=False)
    earlier = json.loads((args.guided_reference / "metadata.json").read_text(encoding="utf8"))
    assert earlier["weight_sha256"] == CHECKPOINT_SHA and earlier["cfg"] == 3
    guided = {(row["seed"], row["t"]): row for row in earlier["runs"]}
    original_manifest = json.loads((args.preview / "meta.json").read_text(encoding="utf8"))
    assert original_manifest["weight_sha256"] == CHECKPOINT_SHA and original_manifest["seed"] == SEED
    assert original_manifest["queries"] == list(GRID) and original_manifest["classes"] == [list(x) for x in LABELS]
    anchors = tuple(sorted({i + delta for i in ANCHORS for delta in (-1, 0, 2)}))
    manifest = []
    for cfg in args.cfg:
        for seed in SEEDS:
            snapshots, original, total = baseline(model, labels, seed, cfg=cfg, anchors=anchors)
            if seed == SEED:
                np.testing.assert_array_equal(np.load(args.preview / f"final_cfg{cfg}.npy"), original)
            for i in ANCHORS:
                t, rejoin = GRID[i], GRID[i + 2]
                state, endpoint, used = snapshots[i]
                earlier_state, earlier_endpoint, _ = snapshots[i - 1]
                baseline_rejoin, _, _ = snapshots[i + 2]
                direct = step(state, endpoint, t, rejoin)
                # Keeping the old V throughout the reverse and return cancels the detour.
                v = (endpoint - state) / (1 - t)
                torch.testing.assert_close(state + (GRID[i - 1] - t) * v + (rejoin - GRID[i - 1]) * v,
                                           direct, atol=2e-6, rtol=1e-5)
                pictures, plans = {}, {}
                for name, offset in ARMS.items():
                    s = t + offset / len(GRID)
                    resume = earlier_state if name == "restore" else None
                    image, future, actual_rejoin, local_v = branch(model, labels, state, endpoint, t, s, rejoin,
                                                                    GRID[i + 3:], cfg, resume)
                    assert used + future == total
                    if name == "uniform":
                        np.testing.assert_array_equal(image, original)
                        torch.testing.assert_close(actual_rejoin, baseline_rejoin, atol=0, rtol=0)
                    if name == "restore":
                        torch.testing.assert_close(local_v, (earlier_endpoint - earlier_state) / (1 - s), atol=0, rtol=0)
                    pictures[name] = image
                    plans[name] = dict(s=s, query_grid=(s, rejoin, *GRID[i + 3:]), future_nfe=future,
                                       total_nfe=total, rejoin_mae=(actual_rejoin-baseline_rejoin).abs()
                                       .mean((1, 2, 3)).tolist(), speed_diff=(local_v-v).abs().mean((1, 2, 3)).tolist())
                if cfg == 3:
                    entry = guided[seed, t]
                    with np.load(args.guided_reference / entry["file"]) as archive:
                        np.testing.assert_array_equal(archive["1.0"], original)
                        pictures["reference"] = archive["reference"]
                    reference_cost = entry["reference_future_nfe"]
                else:
                    times = tuple(np.linspace(t, 1., (len(GRID) - i) * REFERENCE_FACTOR, endpoint=False)[1:])
                    pictures["reference"], reference_cost = tail(model, labels, state, endpoint, t, times, cfg)
                filename = f"cfg-{cfg}-seed-{seed}-step-{i}.npz"
                np.savez(args.out / filename, **pictures)
                manifest.append(dict(cfg=cfg, seed=seed, split="preview" if seed == SEED else "holdout", t=t,
                                     rejoin=rejoin, used_nfe=used, candidate_plans=plans,
                                     reference_future_nfe=reference_cost, file=filename))
                print(f"cfg={cfg} seed={seed} t={t}: pixel-exact Euler, NFE={total}", flush=True)
    summary = dict(weight_sha256=CHECKPOINT_SHA, model_code_sha256=implementation, floor=FLOOR,
                   labels=LABELS, runs=manifest, seconds=perf_counter() - started)
    (args.out / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--guided-reference", type=Path, required=True)
    parser.add_argument("--cfg", nargs="+", type=int, choices=(1, 3), default=[1, 3])
    run(parser.parse_args())
