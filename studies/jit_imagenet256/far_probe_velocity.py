"""Compare an actual reversal and a far velocity probe with equal JiT budgets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from next_query_budget import FLOOR, tail
from preview_endpoints import as_image, CHECKPOINT_SHA, GRID, LABELS, load_model, predict_endpoint, SEED


FAR_TIMES = (.4, .6, .8)
RETURN = .1
NEAR = .05
CFG = 1
SEEDS = (SEED, 169341, 169342)
GAINS = (.10, .25)
REMAINING = tuple(float(q) for q in np.linspace(RETURN, 1., 30, endpoint=False))
INNOVATION_CAP = .5


def get_velocity(endpoint, state, t):
    return (endpoint - state) / max(1 - t, FLOOR)


def rms(value):
    return value.square().mean((1, 2, 3), keepdim=True).sqrt()


def blend(observation, memory, gain):
    innovation = memory - observation
    cap = (INNOVATION_CAP * rms(observation) / rms(innovation).clamp_min(1e-8)).clamp_max(1.)
    return observation + gain * innovation * cap


@torch.inference_mode()
def finish(model, labels, state, memory, gain):
    calls = 0
    history = None
    for t, next_t in zip(REMAINING, (*REMAINING[1:], 1.)):
        prediction, cost = predict_endpoint(model, state, labels, t, CFG)
        observed = get_velocity(prediction, state, t)
        if history is None and memory is not None:
            history = (rms(memory - observed) / rms(observed).clamp_min(1e-8)).flatten().tolist()
        velocity = blend(observed, memory, gain) if memory is not None and gain else observed
        if gain:
            memory = velocity
        state = state + (next_t - t) * velocity
        calls += cost
    assert torch.isfinite(state).all()
    return as_image(state), calls, history


@torch.inference_mode()
def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    model, implementation = load_model(args.checkpoint_dir)
    labels = torch.tensor([value for value, _ in LABELS], device="cuda")
    original = json.loads((args.preview / "meta.json").read_text(encoding="utf8"))
    assert original["weight_sha256"] == CHECKPOINT_SHA and original["seed"] == SEED
    assert original["queries"] == list(GRID) and original["classes"] == [list(x) for x in LABELS]
    args.out.mkdir(parents=True, exist_ok=False)
    cases = []
    for seed in SEEDS:
        print(f"Seed {seed} started", flush=True)
        noise = torch.randn((len(labels), 3, 256, 256), generator=torch.Generator().manual_seed(seed)).cuda()
        if seed == SEED:
            np.testing.assert_array_equal(noise.cpu().numpy(), np.load(args.preview / "initial.npy"))
        prediction, initial_cost = predict_endpoint(model, noise, labels, 0., CFG)
        v0 = get_velocity(prediction, noise, 0.)
        baseline, cost = tail(model, labels, noise, prediction, 0., GRID[1:], CFG)
        if seed == SEED:
            np.testing.assert_array_equal(baseline, np.load(args.preview / "final_cfg1.npy"))
        assert cost + initial_cost == 32
        ref, ref_cost = tail(model, labels, noise, prediction, 0., tuple(i / 128 for i in range(1, 128)), CFG)
        assert initial_cost + ref_cost == 128
        x_near, x_return = (noise + q * v0 for q in (NEAR, RETURN))
        near_prediction, near_cost = predict_endpoint(model, x_near, labels, NEAR, CFG)
        v_near = get_velocity(near_prediction, x_near, NEAR)

        images = {"uniform": baseline, "reference": ref}
        plans = {"uniform": dict(s=GRID[1], total_nfe=32, queries=GRID)}
        if seed == SEED:
            half, half_cost = tail(model, labels, noise, prediction, 0., tuple(i / 64 for i in range(1, 64)), CFG)
            assert initial_cost + half_cost == 64
            images["reference_half"] = half
        cases_to_run = [("near_plain", x_near + (RETURN - NEAR) * v_near, v_near, NEAR, near_cost, (0., *GAINS))]
        return_gaps = {}
        for far in FAR_TIMES:
            x_far = noise + far * v0
            far_prediction, far_cost = predict_endpoint(model, x_far, labels, far, CFG)
            v_far = get_velocity(far_prediction, x_far, far)
            x_reverse = x_far + (RETURN - far) * v_far
            torch.testing.assert_close(x_far + (RETURN - far) * v0, x_return, atol=2e-6, rtol=1e-5)
            gains = (0., *GAINS) if far == max(FAR_TIMES) else (0., GAINS[-1])
            cases_to_run.extend(((f"far_{far:.2f}_restore", x_return, v_far, far, far_cost, gains),
                                 (f"far_{far:.2f}_reverse", x_reverse, v_far, far, far_cost, gains)))
            return_gaps[f"{far:.2f}"] = (x_reverse - x_return).abs().mean((1, 2, 3)).tolist()
            if far == max(FAR_TIMES):
                diagnostics = dict(first=as_image(prediction), near_input=as_image(x_near),
                                   near_prediction=as_image(near_prediction), far_input=as_image(x_far),
                                   far_prediction=as_image(far_prediction), restored=as_image(x_return),
                                   physical_reverse=as_image(x_reverse))
        for arm, state, memory, probe, probe_cost, gains in cases_to_run:
            for gain in gains:
                key = arm if gain == 0 else f"{arm}_ema_{gain:.2f}"
                image, forward_cost, innovation = finish(model, labels, state, memory, gain)
                assert initial_cost + probe_cost + forward_cost == 32
                images[key] = image
                plans[key] = dict(s=probe, gain=gain, total_nfe=32, queries=(0., probe, *REMAINING),
                                  incoming_velocity_gap_over_local_rms=innovation)
        file = f"seed-{seed}-far-probe.npz"
        np.savez(args.out / file, **images)
        np.savez(args.out / f"seed-{seed}-diagnostic-images.npz", **diagnostics)
        cases.append(dict(file=file, seed=seed, t=0., split="calibration" if seed == SEED else "holdout",
                          candidate_plans=plans, diagnostics=f"seed-{seed}-diagnostic-images.npz",
                          return_mae_vs_restore=return_gaps))
        print(f"Seed {seed}: all {len(plans)} candidates replayed under 32 calls", flush=True)
    meta = dict(weight_sha256=CHECKPOINT_SHA, implementation_sha256=implementation, cfg=CFG,
                labels=LABELS, near=NEAR, far_times=FAR_TIMES, return_t=RETURN, gains=GAINS,
                innovation_cap=INNOVATION_CAP, reference_nfe=128, calibration_reference_nfe=64,
                runs=cases, seconds=perf_counter() - started)
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    run(parser.parse_args())
