"""Standalone maximum-likelihood estimation of a bounded endpoint correction."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import t as student
import torch
from torch import nn

from benchmark_fields import FIELDS, RADIAL, field_for, reference
from eval_clock_mmd import dump
from low_nfe_ring import load_field
from ring_timeprime_oracle import EPS, STEPS
from ring_timeprime_x0 import best_scale


SAMPLE_COUNT = 384
FIT = tuple(range(163100, 163108))
VALIDATE = (163108, 163109)
TEST = tuple(range(163110, 163118))
FRESH_TEST = tuple(range(163120, 163128))
SNAPSHOTS = (4, 8, 16, 24, 28, 31)
TIMES = np.linspace(.05, 1, 48)
SCALES = 1 / TIMES
CHECKPOINTS = (100, 200, 300, 400)
TRANSFER = ("unequal_pair", "grid9")
METHODS = ("raw", "time_only", "mle_without_x0", "mle_with_x0", "oracle_grid", "oracle")
READOUTS = ("median_with_x0", "guarded_with_x0", "guarded_without_x0")


def noise(seeds):
    return np.concatenate([np.random.default_rng(seed).standard_normal((SAMPLE_COUNT, 2))
                           for seed in seeds])


@torch.inference_mode()
def learned_ring(path, origin):
    net = load_field(path)
    radius = np.linalg.norm(origin, axis=1, keepdims=True)
    direction = origin / radius
    state = torch.tensor(radius, dtype=torch.float32)
    samples = []
    for step in range(STEPS):
        t = step / STEPS
        prediction = net(state, torch.full_like(state, t))
        if step in SNAPSHOTS:
            samples.append((step, state.numpy() * direction, prediction.numpy() * direction))
        state = state + (prediction - state) / (STEPS * (1 - t))
    endpoint, _ = reference("ring", radius)
    return samples, endpoint * direction, 0.0


def ideal(name, origin):
    velocity = field_for(name)
    radial = name in RADIAL
    state = np.linalg.norm(origin, axis=1, keepdims=True) if radial else origin
    direction = origin / state if radial else None
    endpoint, gap = reference(name, state)
    samples = []
    for step in range(STEPS):
        t = step / STEPS
        slope = velocity(state, np.full(len(state), t))
        prediction = state + (1 - t) * slope
        if step in SNAPSHOTS:
            samples.append((step, state * direction, prediction * direction) if radial
                           else (step, state, prediction))
        state = state + slope / STEPS
    return samples, endpoint * direction if radial else endpoint, gap


def dataset(samples, origin, endpoint, seeds):
    sets = {}
    base_seeds = np.repeat(seeds, SAMPLE_COUNT)
    for step, state, prediction in samples:
        disp = prediction - origin
        truth = endpoint - origin
        dot = np.einsum("ij,ij->i", disp, truth)
        disp_sq = np.einsum("ij,ij->i", disp, disp)
        truth_sq = np.einsum("ij,ij->i", truth, truth)
        scale = best_scale(dot, disp_sq)
        near = np.argmin(abs(scale[:, None] - SCALES), axis=1)
        reconstructed = disp[:, None, :] * SCALES[None, :, None]
        numerically_close = np.sum(np.square(reconstructed - truth[:, None, :]), axis=2)
        np.testing.assert_allclose(numerically_close[np.arange(len(near)), near],
                                   numerically_close.min(axis=1), atol=1e-11)
        parallel_sq = np.divide(dot**2, truth_sq, out=np.zeros_like(dot), where=truth_sq > EPS)
        orthogonal_sq = np.maximum(disp_sq - parallel_sq, 0)
        feature = np.column_stack((np.full(len(origin), step / STEPS), state, prediction, origin))
        records = dict(feature=feature, label=near, scale=scale, dot=dot, disp_sq=disp_sq,
                       truth_sq=truth_sq, orthogonal_sq=orthogonal_sq, seed=base_seeds)
        for key, value in records.items():
            sets.setdefault(key, []).append(value)
    return {key: np.concatenate(parts) for key, parts in sets.items()}


def select(data, seeds):
    keep = np.isin(data["seed"], seeds)
    return {key: value[keep] for key, value in data.items()}


def combine(sources, seeds):
    data = [select(source, seeds) for source in sources]
    return {key: np.concatenate([item[key] for item in data]) for key in data[0]}


def transformed(feature, with_origin):
    feature = feature.astype(np.float32, copy=True)
    if not with_origin:
        feature[:, -2:] = 0
    return feature


def fit(sources, with_origin, rng_seed):
    training = combine(sources, FIT)
    validation = combine(sources, VALIDATE)
    x = transformed(training["feature"], with_origin)
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    x = torch.from_numpy((x - mean) / std)
    y = torch.from_numpy(training["label"])
    vx = torch.from_numpy((transformed(validation["feature"], with_origin) - mean) / std)
    vy = torch.from_numpy(validation["label"])
    rng = torch.Generator().manual_seed(rng_seed)
    torch.manual_seed(rng_seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(),
                          nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, len(TIMES)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    loss_fn = nn.CrossEntropyLoss()
    best = float("inf")
    history = {}
    for update in range(1, CHECKPOINTS[-1] + 1):
        batch = torch.randint(len(x), (512,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss_fn(model(x[batch]), y[batch]).backward()
        optimizer.step()
        if update in CHECKPOINTS:
            with torch.inference_mode():
                loss = float(loss_fn(model(vx), vy))
            history[update] = loss
            if loss < best:
                best = loss
                checkpoint = copy.deepcopy(model.state_dict())
                chosen = update
    model.load_state_dict(checkpoint)
    return (model.eval(), mean, std, with_origin), dict(chosen=chosen, validation_nll=history)


@torch.inference_mode()
def infer(fitted, data):
    model, mean, std, with_origin = fitted
    x = transformed(data["feature"], with_origin)
    probs = model(torch.from_numpy((x - mean) / std)).softmax(1).numpy().astype(float)
    return probs / probs.sum(1, keepdims=True)


def time_only(train, test):
    probs = np.empty((len(test["seed"]), len(TIMES)))
    for t in np.unique(test["feature"][:, 0]):
        mask = train["feature"][:, 0] == t
        counts = np.bincount(train["label"][mask], minlength=len(TIMES)) + .5
        probs[test["feature"][:, 0] == t] = counts / counts.sum()
    return probs


def scale_readouts(probs):
    median_index = (np.cumsum(probs, axis=1) >= .5).argmax(axis=1)
    return {"mean": probs @ SCALES, "median": SCALES[median_index]}


def guarded(model, validation, test, probs, choices):
    on_validation = scale_readouts(infer(model, validation))
    on_test = scale_readouts(probs)
    prediction = np.ones(len(test["seed"]))
    for t in np.unique(test["feature"][:, 0]):
        val = validation["feature"][:, 0] == t
        te = test["feature"][:, 0] == t
        best = np.inf
        for readout in ("median", "mean"):
            for strength in (0, .25, .5, .75, 1):
                scale = 1 + strength * (on_validation[readout][val] - 1)
                loss = np.mean(scale**2 * validation["disp_sq"][val] - 2 * scale * validation["dot"][val]
                               + validation["truth_sq"][val])
                if loss < best:
                    best = loss
                    prediction[te] = 1 + strength * (on_test[readout][te] - 1)
                    choices[str(t)] = dict(readout=readout, strength=strength, validation_mse=loss)
    return prediction


def score(data, probs, decisions):
    scales = {"raw": np.ones(len(data["seed"])), "oracle_grid": SCALES[data["label"]],
              "oracle": data["scale"]}
    scales.update({key: val @ SCALES for key, val in probs.items()})
    scales.update(decisions)
    values = {}
    for method, scale in scales.items():
        mse = np.maximum(scale**2 * data["disp_sq"] - 2 * scale * data["dot"] + data["truth_sq"], 0)
        values[method] = dict(mse=mse, time_mae=abs(1 / scale - 1 / data["scale"]),
                              corrected=(scale > 1.001))
        if method in probs:
            values[method]["nll"] = -np.log(probs[method][np.arange(len(scale)), data["label"]].clip(1e-12))
        assert np.isfinite(mse).all()
    for result in values.values():
        assert np.all(values["oracle"]["mse"] <= result["mse"] + 1e-10)
    return values


def evaluate(name, phase, training, data, models, keep_methods, test_seeds, choices=None):
    train = combine(training, (*FIT, *VALIDATE))
    test = select(data, test_seeds)
    probs = {"time_only": time_only(train, test)}
    probs.update({key: infer(value, test) for key, value in models.items()})
    decisions = {}
    if choices is not None:
        validation = combine(training, VALIDATE)
        decisions["median_with_x0"] = scale_readouts(probs["mle_with_x0"])["median"]
        for with_origin in ("with_x0", "without_x0"):
            key = f"mle_{with_origin}"
            if key in models:
                decisions[f"guarded_{with_origin}"] = guarded(
                    models[key], validation, test, probs[key], choices.setdefault(key, {}))
    values = score(test, probs, decisions)
    rows = []
    for t in (None, *(step / STEPS for step in SNAPSHOTS)):
        active_time = np.ones(len(test["seed"]), dtype=bool) if t is None else test["feature"][:, 0] == t
        for seed in test_seeds:
            active = active_time & (test["seed"] == seed)
            for method in keep_methods:
                metrics = {k: np.mean(v[active]) for k, v in values[method].items()}
                rows.append(dict(benchmark=name, phase=phase, time="all" if t is None else t, seed=seed,
                                 method=method, n=int(active.sum()), mse=metrics["mse"],
                                 time_mae=metrics["time_mae"], corrected=metrics["corrected"],
                                 nll=metrics.get("nll", ""), offaxis_mse=test["orthogonal_sq"][active].mean(),
                                 reverse=np.mean(test["dot"][active] <= 0),
                                 short_prediction=np.mean(test["disp_sq"][active] < .05**2)))
    return rows


def summarize(rows):
    grouped = {}
    for row in rows:
        group = (row["benchmark"], row["phase"], row["time"])
        grouped.setdefault(group, {}).setdefault(row["method"], []).append(row)
    summary = []
    for (name, phase, time), group in grouped.items():
        raw = np.array([r["mse"] for r in group["raw"]])
        oracle = np.array([r["mse"] for r in group["oracle"]])
        for method, records in group.items():
            result = dict(benchmark=name, phase=phase, time=time, method=method)
            for key in ("mse", "time_mae", "nll", "corrected", "offaxis_mse", "reverse", "short_prediction"):
                vals = [r[key] for r in records if r[key] != ""]
                result[key] = np.mean(vals) if vals else ""
            difference = np.array([r["mse"] for r in records]) - raw
            half_width = student.ppf(.975, len(records) - 1) * difference.std(ddof=1) / np.sqrt(len(records))
            result.update(gain_fraction=-difference.mean() / raw.mean(),
                          oracle_gain_captured=-difference.mean() / max(EPS, (raw - oracle).mean()),
                          delta_lo=difference.mean() - half_width, delta_hi=difference.mean() + half_width)
            summary.append(result)
    return summary


def main(args):
    torch.set_num_threads(2)
    start = time.perf_counter()
    test_seeds = FRESH_TEST if args.readout_check else TEST
    seeds = (*FIT, *VALIDATE, *test_seeds)
    origin = noise(seeds)
    registry = {}
    references = {}
    locked = {}
    rows = []
    if args.ring_checkpoints:
        checkpoints = {f"learned_ring_{i}": path for i, path in enumerate(args.ring_checkpoints, start=1)}
        names = tuple(checkpoints)
    else:
        checkpoints = {"learned_ring": args.ring_weights}
        names = (*FIELDS, *checkpoints)
    for index, name in enumerate(names):
        path = checkpoints.get(name)
        samples, endpoint, gap = learned_ring(path, origin) if path is not None else ideal(name, origin)
        data = registry[name] = dataset(samples, origin, endpoint, seeds)
        references[name] = dict(rk4_125_vs_250_rms=gap, source="frozen checkpoint" if path is not None
                                else "analytical conditional endpoint")
        models = {}
        locked[name] = {}
        fit_seed = 163200 + (len(FIELDS) if path is not None else index)
        for key, with_origin in (("mle_without_x0", False), ("mle_with_x0", True)):
            models[key], locked[name][key] = fit([data], with_origin, fit_seed)
        choices = locked[name].setdefault("decisions", {}) if args.readout_check else None
        methods = (*METHODS, *READOUTS) if args.readout_check else METHODS
        rows.extend(evaluate(name, "in_domain", [data], data, models, methods, test_seeds, choices))
        print(f"{name}: in-domain complete", flush=True)
    for index, name in enumerate(() if args.ring_checkpoints else TRANSFER):
        sources = [registry[key] for key in FIELDS if key != name]
        fitted, locked[f"transfer_{name}"] = fit(sources, True, 163300 + index)
        methods = ("raw", "time_only", "mle_with_x0", "oracle_grid", "oracle")
        choices = locked[f"transfer_{name}"].setdefault("decisions", {}) if args.readout_check else None
        if args.readout_check:
            methods = (*methods, "median_with_x0", "guarded_with_x0")
        rows.extend(evaluate(name, "other_datasets", sources, registry[name], {"mle_with_x0": fitted},
                             methods, test_seeds, choices))
        print(f"{name}: cross-dataset complete", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "paired.csv", rows)
    dump(args.out / "summary.csv", summarize(rows))
    meta = dict(references=references,
                fit_seeds=FIT, validation_seeds=VALIDATE, test_seeds=test_seeds, samples_per_seed=SAMPLE_COUNT,
                snapshots=SNAPSHOTS, shared_calls=STEPS, times=TIMES.tolist(), locked=locked,
                torch=str(torch.__version__), numpy=np.__version__, cpu_threads=torch.get_num_threads(),
                seconds=time.perf_counter() - start)
    if args.ring_checkpoints:
        meta["checkpoints"] = {name: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                               for name, path in checkpoints.items()}
    else:
        meta.update(weights=str(args.ring_weights), weight_sha256=hashlib.sha256(args.ring_weights.read_bytes()).hexdigest())
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ring-weights", type=Path, default=Path(".tmp/x1-low-v1/field.pt"))
    parser.add_argument("--ring-checkpoints", type=Path, nargs="+",
                        help="Run only these frozen Ring checkpoints, each independently calibrated.")
    parser.add_argument("--readout-check", action="store_true")
    main(parser.parse_args())
