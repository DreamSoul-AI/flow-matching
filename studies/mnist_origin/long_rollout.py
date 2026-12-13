"""Measure endpoint feedback under longer MNIST sampling schedules."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import t

from evaluate import Endpoint, SEEDS, images, kernel, torch
from separate_times import save


BUDGETS = (8, 16, 32, 64, 128, 256)
METHODS = ("euler", "inferred_x0", "fixed", "fixed_clipped_feedback")


def statistics(x):
    return dict(rms=float(x.square().mean().sqrt()), variance=float(x.var(0).mean()),
                outside=float((x.abs() > 1).float().mean()), peak=float(x.abs().max()))


def generate(model, initial, budget, method):
    state = initial
    trace = []
    markers = {budget // 4, budget // 2, 3 * budget // 4, 7 * budget // 8, budget - 1}
    for i in range(budget):
        query_t, next_t = i / budget, (i + 1) / budget
        end = model(state, state.new_full((len(state), 1), query_t))
        if i in markers:
            trace.append(dict(t=query_t, stage="final" if i == budget - 1 else f"{query_t:g}",
                              **statistics(end)))
        if method == "euler":
            state = state + (next_t - query_t) * ((end - state) / (1 - query_t))
        elif i == budget - 1:
            state = end
        elif method == "inferred_x0":
            inferred = (state - query_t * end) / (1 - query_t)
            state = (1 - next_t) * inferred + next_t * end
        else:
            feedback = end.clamp(-1, 1) if method == "fixed_clipped_feedback" else end
            state = (1 - next_t) * initial + next_t * feedback
    assert torch.isfinite(state).all()
    return state, trace


def repeated(model, initial, start, query_t):
    estimate = start
    for step in range(1, 33):
        state = (1 - query_t) * initial + query_t * estimate
        estimate = model(state, state.new_full((len(state), 1), query_t))
        assert torch.isfinite(estimate).all()
        if step in (1, 4, 8, 16, 32):
            yield dict(t=query_t, iteration=step, **statistics(estimate))


def summarize(rows):
    result = []
    for b in BUDGETS:
        groups = {
            method: np.array([[r[k] for k in ("raw", "clip", "rms", "variance", "outside", "peak")]
                              for r in rows if r["budget"] == b and r["method"] == method]).reshape(3, 12, 6)
            for method in METHODS
        }
        for method, group in groups.items():
            diff = (group[:, :, 0] - groups["euler"][:, :, 0]).mean(0)
            width = t.ppf(.975, 11) * diff.std(ddof=1) / np.sqrt(12)
            raw, clip, rms, variance, outside, _ = group.mean((0, 1))
            result.append(dict(budget=b, method=method, raw=raw, clip=clip, rms=rms,
                               variance_ratio=variance, outside=outside, peak=group[:, :, 5].max(),
                               raw_delta=diff.mean(), lo=diff.mean()-width, hi=diff.mean()+width))
    return result


@torch.inference_mode()
def run(weights, prior, out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    data, digest = images("t10k")
    assert json.loads((prior / "eval.json").read_text())["test_sha256"] == digest
    permutation = torch.randperm(len(data), generator=torch.Generator().manual_seed(144000))
    scores, trajectories, stationary, checks = [], [], [], []
    for model_seed in SEEDS:
        path = weights / f"{model_seed}.pt"
        expected = json.loads((prior / f"{model_seed}.json").read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["weights_sha256"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["target"] == "paired_x1"
        model = Endpoint().eval()
        model.load_state_dict(checkpoint["weights"])
        calls = []
        model.register_forward_hook(lambda _, args, __: calls.append(len(args[0])))
        for index, seed in enumerate(range(145004, 145016), start=4):
            target = data[permutation[512*index:512*index+256]]
            initial = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
            ref_kernel = kernel(target, target)
            ref_var = float(target.var(0).mean())
            tag = dict(model=model_seed, seed=seed)
            for budget in BUDGETS:
                for method in METHODS:
                    calls.clear()
                    x, path_trace = generate(model, initial, budget, method)
                    assert calls == [len(initial)] * budget
                    if method == "euler":
                        euler = x
                        if budget == 8:
                            anchor = x
                    elif method == "inferred_x0":
                        torch.testing.assert_close(x, euler, atol=2e-5, rtol=2e-5)
                        checks.append(dict(**tag, budget=budget, max_error=float((x-euler).abs().max())))
                    raw = 1000 * (kernel(x,x)+ref_kernel-2*kernel(x,target))
                    bounded = x.clamp(-1,1)
                    clip = 1000 * (kernel(bounded,bounded)+ref_kernel-2*kernel(bounded,target))
                    assert torch.isfinite(raw) and torch.isfinite(clip)
                    stats = statistics(x)
                    stats["variance"] /= ref_var
                    scores.append(dict(**tag, budget=budget, method=method, raw=float(raw), clip=float(clip), **stats))
                    trajectories.extend(dict(**tag, budget=budget, method=method, **r) for r in path_trace)
            for query_t in (.75, .875, .95):
                stationary.extend(dict(**tag, **r) for r in repeated(model, initial, anchor, query_t))
        print(model_seed, "done", round(time.perf_counter() - start,2), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "paired.csv", scores)
    save(out / "summary.csv", summarize(scores))
    save(out / "trajectory.csv", trajectories)
    save(out / "constant_time.csv", stationary)
    save(out / "equivalence.csv", checks)
    (out / "meta.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start, torch=str(torch.__version__),
                                                  data_sha256=digest, dtype="float32", threads=2), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "prior", "out"):
        parser.add_argument(arg, type=Path)
    config = parser.parse_args()
    run(config.weights, config.prior, config.out)
