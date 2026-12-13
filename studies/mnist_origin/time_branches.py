"""Separate endpoint time inference from the next interpolation decision."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import t

from euler_baseline import forward_euler
from evaluate import Endpoint, SEEDS, images, kernel, torch
from separate_times import save


ANCHORS = (.25, .5, .75)
BUDGETS = (1, 3)
OFFSETS = (-.2, -.1, -.05, 0., .05, .1, .2)
FRACTIONS = (-.75, -.5, -.25, 0., .125, .25, .375, .5)


def predict(net, state, query):
    return net(state, state.new_full((len(state), 1), query))


def advance(state, endpoint, current, following):
    origin = (state - current * endpoint) / (1 - current)
    result = (1 - following) * origin + following * endpoint
    direct = state + (following - current) / (1 - current) * (endpoint - state)
    torch.testing.assert_close(result, direct, atol=2e-5, rtol=2e-5)
    return result


def prefixes(net, initial):
    state = initial
    saved = {}
    for i in range(6):
        current, following = i / 8, (i + 1) / 8
        state = advance(state, predict(net, state, current), current, following)
        if following in ANCHORS:
            saved[following] = state
    return saved


def rollout_tail(net, state, endpoint, current, budget, fraction, calls):
    first = current + fraction * (1 - current)
    later = [current + (1 - current) * i / (budget + 1) for i in range(2, budget + 1)]
    grid = [first, *later]
    assert all(0 <= s < 1 for s in grid)
    assert all(a <= b for a, b in zip(grid, grid[1:]))
    calls.clear()
    for following in grid:
        state = advance(state, endpoint, current, following)
        endpoint = predict(net, state, following)
        current = following
    assert len(calls) == budget and np.allclose(calls, grid, atol=1e-7, rtol=0)
    return endpoint


def score(output, target, reference):
    def distance(x):
        return float(1000 * (kernel(x, x) + reference - 2 * kernel(x, target)))
    return dict(raw=distance(output), clip=distance(output.clamp(-1, 1)),
                outside=float((output.abs() > 1).float().mean()))


def interval(diff):
    """Paired seed interval after averaging across model seeds."""
    seed_mean = diff.mean(axis=0)
    half = t.ppf(.975, len(seed_mean) - 1) * seed_mean.std(ddof=1) / np.sqrt(len(seed_mean))
    return dict(delta=seed_mean.mean(), lo=seed_mean.mean()-half, hi=seed_mean.mean()+half,
                improved_models=int((diff.mean(axis=1) < 0).sum()))


def select(cal_infer, cal_acquire):
    q_choice, s_choices = {}, {}
    for current in ANCHORS:
        def loss_q(offset):
            return np.mean([r["teacher64_mse"] for r in cal_infer
                            if r["time"] == current and r["offset"] == offset])
        q_choice[current] = min(OFFSETS, key=loss_q)
        candidates = [f for f in FRACTIONS if current + f * (1-current) >= 0]
        def loss_s(fraction, budgets):
            return np.mean([r["raw"] for r in cal_acquire if r["time"] == current
                            and r["budget"] in budgets and r["fraction"] == fraction])
        shared = min(candidates, key=lambda f: loss_s(f, BUDGETS))
        for budget in BUDGETS:
            s_choices[current, budget] = dict(
                free=min(candidates, key=lambda f: loss_s(f, (budget,))),
                forward=min((f for f in candidates if f >= 0), key=lambda f: loss_s(f, (budget,))),
                shared=shared,
            )
    return q_choice, s_choices


def load_models(weights, prior):
    for model_seed in SEEDS:
        path = weights / f"{model_seed}.pt"
        manifest = json.loads((prior / f"{model_seed}.json").read_text())
        assert manifest["weights_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["target"] == "paired_x1"
        model = Endpoint().eval()
        model.load_state_dict(checkpoint["weights"])
        calls = []
        model.register_forward_hook(lambda _model, args, _out, calls=calls: calls.append(float(args[1][0, 0])))
        yield model_seed, model, calls


def summaries(inference, acquisition):
    infer_result, acquire_result = [], []
    for current in ANCHORS:
        for metric, control, arms in (
            ("teacher32_mse", "nominal", ("calibrated",)),
            ("teacher64_mse", "nominal", ("calibrated",)),
            ("true_mse", "nominal", ("calibrated", "estimated_time")),
            ("true_mse", "wrong_time", ("estimated_time",)),
        ):
            def values(arm):
                return np.array([r[metric] for r in inference if r["time"] == current
                                 and r["arm"] == arm]).reshape(3, 12)
            base = values(control)
            for arm in arms:
                comparison = values(arm)
                infer_result.append(dict(time=current, metric=metric, arm=arm, control=control,
                                         baseline=base.mean(), value=comparison.mean(),
                                         **interval(comparison-base)))
        for budget in BUDGETS:
            for scale in ("raw", "clip"):
                def values(arm):
                    return np.array([r[scale] for r in acquisition if r["time"] == current
                                     and r["budget"] == budget and r["arm"] == arm]).reshape(3, 12)
                for arm, control in (("inference_only", "neither"), ("acquisition_only", "neither"),
                                     ("both", "neither"), ("acquisition_only", "forward"),
                                     ("acquisition_only", "shared"), ("both", "acquisition_only")):
                    comparison, base = values(arm), values(control)
                    acquire_result.append(dict(time=current, budget=budget, metric=scale, arm=arm,
                                               control=control, baseline=base.mean(), value=comparison.mean(),
                                               **interval(comparison-base)))
    return infer_result, acquire_result


@torch.inference_mode()
def run(weights, prior, out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    data, digest = images("t10k")
    assert json.loads((prior / "eval.json").read_text())["test_sha256"] == digest
    perm = torch.randperm(len(data), generator=torch.Generator().manual_seed(147000))
    batches = data[perm[:16*192]].reshape(16, 192, 784)
    models = list(load_models(weights, prior))
    cal_infer, cal_acquire, inference, acquisition = [], [], [], []
    for calibrating, samples in ((True, range(4)), (False, range(4, 16))):
        if not calibrating:
            q_choice, s_choices = select(cal_infer, cal_acquire)
        for model_seed, model, calls in models:
            for index in samples:
                seed = 147100 + index
                target, reference = batches[index].chunk(2)
                initial = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
                yy = kernel(reference, reference)
                states = prefixes(model, initial)
                teacher64 = forward_euler(model, initial, tuple(i/64 for i in range(64)))
                if not calibrating:
                    teacher32 = forward_euler(model, initial, tuple(i/32 for i in range(32)))
                for current, state in states.items():
                    tag = dict(model=model_seed, seed=seed, time=current)
                    nominal = predict(model, state, current)
                    if calibrating:
                        for offset in OFFSETS:
                            endpoint = predict(model, state, current+offset)
                            cal_infer.append(dict(**tag, offset=offset,
                                                  teacher64_mse=float((endpoint-teacher64).square().mean())))
                        for budget in BUDGETS:
                            for fraction in FRACTIONS:
                                if current + fraction*(1-current) < 0:
                                    continue
                                output = rollout_tail(model, state, nominal, current, budget, fraction, calls)
                                cal_acquire.append(dict(**tag, budget=budget, fraction=fraction,
                                                        **score(output, reference, yy)))
                        continue
                    calibrated_query = current + q_choice[current]
                    adapted = predict(model, state, calibrated_query)
                    true_state = (1-current)*initial+current*target
                    estimated = (1-(true_state*initial).sum(1)/(initial*initial).sum(1)).clamp(0, .999)
                    for arm, query, prediction in (
                        ("nominal", current, nominal), ("calibrated", calibrated_query, adapted),
                        ("estimated_time", None, None), ("wrong_time", min(.999, current+.15), None),
                    ):
                        query_input = estimated[:, None] if query is None else true_state.new_full((len(target), 1), query)
                        recovered = model(true_state, query_input)
                        inference.append(dict(**tag, arm=arm, query=float(query_input.mean()),
                                              time_mae=float((query_input-current).abs().mean()),
                                              true_mse=float((recovered-target).square().mean()),
                                              teacher32_mse=None if prediction is None else float((prediction-teacher32).square().mean()),
                                              teacher64_mse=None if prediction is None else float((prediction-teacher64).square().mean())))
                    for budget in BUDGETS:
                        decisions = s_choices[current, budget]
                        uniform = 1/(budget+1)
                        arms = (
                            ("neither", current, nominal, uniform),
                            ("inference_only", calibrated_query, adapted, uniform),
                            ("acquisition_only", current, nominal, decisions["free"]),
                            ("both", calibrated_query, adapted, decisions["free"]),
                            ("forward", current, nominal, decisions["forward"]),
                            ("shared", current, nominal, decisions["shared"]),
                        )
                        for arm, query, endpoint, fraction in arms:
                            output = rollout_tail(model, state, endpoint, current, budget, fraction, calls)
                            acquisition.append(dict(**tag, budget=budget, nfe=int(8*current)+1+budget,
                                                    arm=arm, query=query, fraction=fraction,
                                                    next_t=current+fraction*(1-current), **score(output, reference, yy)))
    out.mkdir(parents=True, exist_ok=False)
    infer_result, acquire_result = summaries(inference, acquisition)
    for name, rows in (("inference_cal", cal_infer), ("acquisition_cal", cal_acquire),
                       ("inference_test", inference), ("acquisition_test", acquisition),
                       ("inference_summary", infer_result), ("acquisition_summary", acquire_result)):
        save(out / f"{name}.csv", rows)
    meta = dict(seconds=time.perf_counter()-start, data_sha256=digest, torch=str(torch.__version__), threads=2)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "prior", "out"):
        parser.add_argument(name, type=Path)
    config = parser.parse_args()
    run(config.weights, config.prior, config.out)
