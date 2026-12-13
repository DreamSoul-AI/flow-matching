"""Replay standard Euler and fixed-origin controls on the same MNIST batches."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

from evaluate import Endpoint, SEEDS, images, kernel, sample, torch
from separate_times import save


def forward_euler(net, initial, grid):
    state = initial
    for current_t, next_t in zip(grid, (*grid[1:], 1.)):
        endpoint = net(state, state.new_full((len(state), 1), current_t))
        velocity = (endpoint - state) / (1 - current_t)
        state = state + (next_t - current_t) * velocity
    return state


@torch.inference_mode()
def run(weights, prior, out):
    torch.set_num_threads(2)
    data, digest = images("t10k")
    assert json.loads((prior / "eval.json").read_text())["test_sha256"] == digest
    permutation = torch.randperm(len(data), generator=torch.Generator().manual_seed(144000))
    schedules = {(n, "uniform"): tuple(i / n for i in range(n)) for n in (2, 3, 4, 5, 8, 16)}
    schedules[3, "matched"] = (0., .5, .5)
    schedules[5, "matched"] = (0., .5, .5, .5 + .5 / 3, .5 + .5 * 2 / 3)
    methods = ("euler", "inferred_x0", "fixed")
    rows = []
    checks = []
    for model_seed in SEEDS:
        path = weights / f"{model_seed}.pt"
        record = json.loads((prior / f"{model_seed}.json").read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["weights_sha256"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["target"] == "paired_x1"
        net = Endpoint().eval()
        net.load_state_dict(checkpoint["weights"])
        calls = []
        net.register_forward_hook(lambda _model, args, _output: calls.append((float(args[1][0, 0]), args[0])))
        for i, seed in enumerate(range(145004, 145016), start=4):
            target = data[permutation[512 * i:512 * i + 256]]
            initial = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
            self_kernel = kernel(target, target)
            for (nfe, schedule), grid in schedules.items():
                for method in methods:
                    calls.clear()
                    if method == "euler":
                        output = forward_euler(net, initial, grid)
                    else:
                        output = sample(net, initial, grid, "euler" if method == "inferred_x0" else "fixed", seed)
                    assert len(calls) == nfe and np.allclose([time for time, _ in calls], grid)
                    assert torch.isfinite(output).all()
                    if method == "euler":
                        euler_states = [state for _, state in calls]
                        euler_output = output
                    elif method == "inferred_x0":
                        query_errors = []
                        for euler_state, (_, inferred_state) in zip(euler_states, calls):
                            torch.testing.assert_close(euler_state, inferred_state, atol=2e-5, rtol=2e-5)
                            query_errors.append(float((euler_state - inferred_state).abs().max()))
                        torch.testing.assert_close(euler_output, output, atol=2e-5, rtol=2e-5)
                        checks.append(dict(model=model_seed, seed=seed, nfe=nfe, schedule=schedule,
                                           max_query_pixel_error=max(query_errors),
                                           max_output_pixel_error=float((euler_output - output).abs().max())))
                    for scale, scored in (("raw", output), ("clip", output.clamp(-1, 1))):
                        score = 1000 * (kernel(scored, scored) + self_kernel - 2 * kernel(scored, target))
                        rows.append(dict(model=model_seed, seed=seed, nfe=nfe, schedule=schedule,
                                         method=method, scale=scale, mmd=float(score)))
    summary = []
    for nfe, schedule in sorted(schedules):
        for scale in ("raw", "clip"):
            scores = [
                np.array([r["mmd"] for r in rows if (r["nfe"], r["schedule"], r["scale"], r["method"])
                          == (nfe, schedule, scale, method)]).reshape(len(SEEDS), 12)
                for method in methods
            ]
            euler, inferred, fixed = scores
            diff = (fixed - euler).mean(axis=0)
            half_width = t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            summary.append(dict(nfe=nfe, schedule=schedule, scale=scale, euler=euler.mean(),
                                inferred_x0=inferred.mean(), fixed=fixed.mean(), delta=diff.mean(),
                                lo=diff.mean() - half_width, hi=diff.mean() + half_width))
    out.mkdir(parents=True, exist_ok=False)
    save(out / "paired.csv", rows)
    save(out / "summary.csv", summary)
    save(out / "equivalence.csv", checks)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
