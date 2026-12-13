"""Measure continuous T prime accuracy separately for each dataset and X1 predictor."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from benchmark_fields import FIELDS, RADIAL, reference
from eval_clock_mmd import dump
from probe_exact_time_posterior_2d import FlowMLP
from ring_timeprime_x0 import best_scale
from timeprime_mle_benchmark import (FIT, SAMPLE_COUNT, SNAPSHOTS, STEPS, VALIDATE, dataset, guarded,
                                     fit, infer, learned_ring, noise, scale_readouts, select)
from train_clock_heads import real


TEST = tuple(range(164120, 164128))
SEEDS = (*FIT, *VALIDATE, *TEST)
NEIGHBORS = (8, 24, 64)
UPDATES = 700


def train_endpoint(name, seed):
    torch.manual_seed(seed)
    model = FlowMLP(64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(UPDATES):
        endpoint = real(name, 256)
        origin = torch.randn_like(endpoint)
        t = torch.rand(len(endpoint))
        state = origin + t[:, None] * (endpoint - origin)
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(model(state, t), endpoint).backward()
        optimizer.step()
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def sampled_states(model, origin):
    state = torch.tensor(origin, dtype=torch.float32)
    result = []
    for step in range(STEPS):
        t = torch.full((len(state),), step / STEPS)
        endpoint = model(state, t)
        if step in SNAPSHOTS:
            result.append((step, state.numpy().astype(float), endpoint.numpy().astype(float)))
        state = state + (endpoint - state) / (STEPS - step)
    return result


def reference_endpoint(name, origin):
    if name in RADIAL:
        radius = np.linalg.norm(origin, axis=1, keepdims=True)
        end, gap = reference(name, radius)
        return origin / radius * end, gap
    return reference(name, origin)


def local_affine(x, y, query):
    """Fit centered affine interpolants with a small slope penalty."""
    scalar = y.ndim == 1
    if scalar:
        y = y[:, None]
    fitted_values = {}
    mean = x.mean(0)
    scale = np.maximum(x.std(0), .05)
    x = (x - mean) / scale
    query = (query - mean) / scale
    distances, neighbors = cKDTree(x).query(query, k=max(NEIGHBORS))
    for k in NEIGHBORS:
        indices = neighbors[:, :k]
        delta = x[indices] - query[:, None, :]
        design = np.concatenate((np.ones((*delta.shape[:2], 1)), delta), axis=2)
        bandwidth = np.maximum(distances[:, k - 1:k], .015)
        weights = np.exp(-2 * (distances[:, :k] / bandwidth)**2)
        transpose = design.transpose(0, 2, 1) * weights[:, None, :]
        ridge = np.diag([0] + [.001] * x.shape[1])
        values = np.linalg.solve(transpose @ design + ridge, transpose @ y[indices])[:, 0]
        fitted_values[k] = values[:, 0] if scalar else values
    return fitted_values


def time_from_reference_direction(split, candidate, unit=None):
    x = split["feature"]
    delta = x[:, 3:5] - x[:, 5:7]
    n = len(candidate)
    d = np.tile(candidate * unit if unit is not None else candidate, (len(x) // n, 1))
    return 1 / best_scale(np.einsum("ij,ij->i", delta, d), split["disp_sq"])


def precision_probabilities(data, radial, training_geometry, validation_origin, test_origin):
    training, validation, test = [select(data, seeds) for seeds in (FIT, VALIDATE, TEST)]
    result = {"raw": np.ones(len(test["seed"]))}
    mse_model, fit_meta = fit([data], True, 164200)
    val_p = infer(mse_model, validation)
    test_p = infer(mse_model, test)
    lock = {}
    result["mle_guarded"] = 1 / guarded(mse_model, validation, test, test_p, lock)
    result["mle_median"] = 1 / scale_readouts(test_p)["median"]

    def geometry_features(x0):
        if radial:
            norm = np.linalg.norm(x0, axis=1, keepdims=True)
            return norm, x0 / norm
        return x0, None

    train_origin, train_endpoint = training_geometry
    train_x, train_unit = geometry_features(train_origin)
    train_d = train_endpoint - train_origin
    train_y = np.sum(train_d * train_unit, axis=1, keepdims=True) if radial else train_d
    val_x, val_unit = geometry_features(validation_origin)
    test_x, test_unit = geometry_features(test_origin)
    all_geometry = local_affine(train_x, train_y, np.concatenate((val_x, test_x)))

    nv = len(val_x)
    val_options = {f"geometry_k{k}": time_from_reference_direction(validation, pred[:nv], val_unit)
                   for k, pred in all_geometry.items()}
    test_options = {f"geometry_k{k}": time_from_reference_direction(test, pred[nv:], test_unit)
                    for k, pred in all_geometry.items()}
    for row in test_options.values():
        assert np.isfinite(row).all()

    def features(split):
        f = split["feature"]
        o = f[:, 5:7]
        state = f[:, 1:3] - o
        predicted = f[:, 3:5] - o
        if radial:
            radius = np.linalg.norm(o, axis=1, keepdims=True)
            direction = o / radius
            return np.column_stack((radius, (state * direction).sum(1), (predicted * direction).sum(1)))
        return np.column_stack((o, state, predicted))

    direct_test = {k: np.empty(len(test["seed"])) for k in NEIGHBORS}
    direct_val = {k: np.empty(len(validation["seed"])) for k in NEIGHBORS}
    train_x, val_x, test_x = (features(split) for split in (training, validation, test))
    for step in SNAPSHOTS:
        t = step / STEPS
        a, b, c = (split["feature"][:, 0] == t for split in (training, validation, test))
        val_size = b.sum()
        options = local_affine(train_x[a], 1 / training["scale"][a],
                               np.concatenate((val_x[b], test_x[c])))
        for k, predictions in options.items():
            predictions = np.clip(predictions, .05, 1.0)
            direct_val[k][b] = predictions[:val_size]
            direct_test[k][c] = predictions[val_size:]
    val_options.update({f"direct_k{k}": time for k, time in direct_val.items()})
    test_options.update({f"direct_k{k}": time for k, time in direct_test.items()})
    truth = 1 / validation["scale"]
    val_mae = {key: np.mean(abs(values - truth)) for key, values in val_options.items()}
    best = min(val_mae, key=val_mae.get)
    best_direct = min((key for key in val_mae if key.startswith("direct")), key=val_mae.get)
    result["continuous"] = test_options[best]
    result["direct_only"] = test_options[best_direct]
    return test, result, dict(chosen=best, direct=best_direct, validation_mae=val_mae,
                              mle_fit=fit_meta, mle_readout=lock)


def report(name, model, data, results):
    t_oracle = 1 / data["scale"]
    rows, point_rows = [], []
    t_observed = data["feature"][:, 0]
    for time in ("all", *(step / STEPS for step in SNAPSHOTS)):
        by_time = np.ones(len(t_oracle), dtype=bool) if time == "all" else t_observed == time
        for subset in ("all", "changed"):
            active = by_time if subset == "all" else by_time & (t_oracle < .999)
            if not active.any():
                continue
            y = t_oracle[active]
            stats = dict(reference_q10=np.quantile(y, .1), reference_median=np.median(y),
                         reference_q90=np.quantile(y, .9), reference_at_one=np.mean(y >= .999),
                         reference_reverse=np.mean(data["dot"][active] <= 0),
                         reference_unrestricted_above_one=np.mean(
                             (data["dot"][active] > 0) & (data["dot"][active] < data["disp_sq"][active])),
                         reference_short=np.mean(data["disp_sq"][active] < .05**2))
            for method, pred in results.items():
                estimate = pred[active]
                error = abs(estimate - y)
                a = 1 / estimate
                loss = a**2 * data["disp_sq"][active] - 2 * a * data["dot"][active] + data["truth_sq"][active]
                rows.append(dict(dataset=name, model=model, time=time, subset=subset, method=method,
                                 n=len(y), **stats, estimate_median=np.median(estimate), time_mae=error.mean(),
                                 time_p90=np.quantile(error, .9), hit_001=np.mean(error <= .01),
                                 hit_002=np.mean(error <= .02), endpoint_mse=np.maximum(loss, 0).mean()))
    for seed in TEST:
        active = data["seed"] == seed
        for method, pred in results.items():
            e = abs(pred[active] - t_oracle[active])
            point_rows.append(dict(dataset=name, model=model, seed=seed, method=method,
                                   n=len(e), time_mae=e.mean(), time_p90=np.quantile(e, .9),
                                   hit_001=np.mean(e <= .01), hit_002=np.mean(e <= .02)))
    return rows, point_rows


def main(args):
    start = time.perf_counter()
    torch.set_num_threads(2)
    all_origin = noise(SEEDS)
    number_per_split = [len(group) * SAMPLE_COUNT for group in (FIT, VALIDATE, TEST)]
    assert sum(number_per_split) == len(all_origin)
    args.weights_out.mkdir(parents=True, exist_ok=False)
    rows, paired, meta = [], [], {}
    for index, name in enumerate(FIELDS):
        endpoint, gap = reference_endpoint(name, all_origin)
        divisions = np.cumsum(number_per_split)[:-1]
        fit_origin, validation_origin, test_origin = np.split(all_origin, divisions)
        fit_endpoint = endpoint[:number_per_split[0]]
        jobs = [(112100 + i, Path(f".tmp/x1-low-v{i+1}/field.pt")) for i in range(3)] if name == "ring" else [
            (164300 + index * 10 + i, args.weights_out / f"{name}-{164300 + index * 10 + i}.pt") for i in range(2)]
        for model, path in jobs:
            if name == "ring":
                samples, _, _ = learned_ring(path, all_origin)
                teacher_mse = None
            else:
                predictor = train_endpoint(name, model)
                torch.save(dict(weights=predictor.state_dict(), hidden=64, seed=model, dataset=name,
                                target="paired_x1_vector", updates=UPDATES), path)
                samples = sampled_states(predictor, all_origin)
                with torch.inference_mode():
                    torch.manual_seed(model + 10000)
                    target = real(name, 4096)
                    origin = torch.randn_like(target)
                    t = torch.rand(len(target))
                    teacher_mse = float((predictor(origin + t[:, None] * (target - origin), t) - target)
                                        .square().sum(1).mean())
            data = dataset(samples, all_origin, endpoint, SEEDS)
            test, results, calibration = precision_probabilities(
                data, name in RADIAL, (fit_origin, fit_endpoint), validation_origin, test_origin)
            table, batches = report(name, model, test, results)
            rows.extend(table)
            paired.extend(batches)
            meta[str(model)] = dict(dataset=name, weights=str(path),
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    reference_gap=gap, teacher_endpoint_mse=teacher_mse, calibration=calibration)
            precision = next(r["time_mae"] for r in table if r["time"] == "all" and r["subset"] == "all"
                             and r["method"] == "continuous")
            print(f"{name} {model}: held-out T prime MAE = {precision:.6f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "accuracy.csv", rows)
    dump(args.out / "by_seed.csv", paired)
    config = dict(models=meta, fit=FIT, validation=VALIDATE, test=TEST, samples_per_seed=SAMPLE_COUNT,
                  times=[step / STEPS for step in SNAPSHOTS], reference_interval=[.05, 1.0],
                  device="cpu", threads=torch.get_num_threads(), torch=str(torch.__version__),
                  numpy=np.__version__, runtime_s=time.perf_counter() - start)
    (args.out / "meta.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights-out", type=Path, required=True)
    main(parser.parse_args())
