"""Leave-out comparison of conditioning T prime on the original Ring noise."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t as student

from benchmark_low_nfe import CAL, N, TEST, dump, radii
from low_nfe_ring import load_field, torch
from ring_timeprime_oracle import EPS, MIN_TIME, SNAPSHOTS, STEPS


NEIGHBORS = (8, 32, 128, 512)
INPUTS = ("without_x0", "with_x0", "shuffled_x0")
METHODS = ("raw", "step_only", *INPUTS, "oracle")
METRICS = ("endpoint", "next_local", "next_chord")
SEEDS = (*CAL, *TEST)
VALIDATION = CAL[-1]


@torch.inference_mode()
def snapshots(net, radius):
    state = torch.tensor(radius[:, None], dtype=torch.float32)
    data = {}
    for step in range(STEPS):
        t = step / STEPS
        prediction = net(state, torch.full_like(state, t))
        if step in SNAPSHOTS:
            data[step] = (state[:, 0].numpy().astype(float), prediction[:, 0].numpy().astype(float))
        state = state + (prediction - state) / (STEPS * (1 - t))
    return data


def features(current, prediction, radius, shuffled_radius):
    orientation = np.sign(current)
    common = np.column_stack((abs(current), prediction * orientation))
    return {
        "without_x0": common,
        "with_x0": np.column_stack((common, radius * orientation)),
        "shuffled_x0": np.column_stack((common, shuffled_radius * orientation)),
    }


def best_scale(numerator, denominator):
    scale = np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator > EPS)
    return np.clip(scale, 1.0, 1 / MIN_TIME)


def fit_scales(inputs, nprod, d2, fit, evaluate, counts):
    # Nearby calibration cases define a local quadratic endpoint loss in 1/T prime.
    train = inputs[fit]
    mean = train.mean(0)
    std = np.maximum(train.std(0), 1e-8)
    tree = cKDTree((train - mean) / std)
    _, indices = tree.query((inputs[evaluate] - mean) / std, k=max(counts))
    if indices.ndim == 1:
        indices = indices[:, None]
    indices = np.flatnonzero(fit)[indices]
    numerator = np.cumsum(nprod[indices], axis=1)
    denominator = np.cumsum(d2[indices], axis=1)
    return {k: best_scale(numerator[:, k - 1], denominator[:, k - 1]) for k in counts}


def score(origin, state, endpoint, prediction, scale, step):
    t = step / STEPS
    fraction = 1 / (STEPS - step)
    reconstructed = origin + scale * (prediction - origin)
    actual_next = state + fraction * (reconstructed - state)
    reference_next = state + fraction * (endpoint - state)
    reference_chord = origin + (t + 1 / STEPS) * (endpoint - origin)
    results = dict(endpoint=(reconstructed - endpoint)**2,
                   next_local=(actual_next - reference_next)**2,
                   next_chord=(actual_next - reference_chord)**2)
    np.testing.assert_allclose(results["next_local"], results["endpoint"] * fraction**2, atol=1e-12)
    return results


def measure(model, step, radius, shuffled_radius, state, prediction, truth, seed_ids):
    t = step / STEPS
    train = np.isin(seed_ids, CAL)
    selection = seed_ids == VALIDATION
    fit = train & ~selection
    test = np.isin(seed_ids, TEST)
    assert not np.any(train & test) and np.all(fit | selection | test)
    disp = prediction - radius
    true_disp = truth - radius
    nprod = disp * true_disp
    d2 = disp**2
    candidate_features = features(state, prediction, radius, shuffled_radius)
    selection_record = dict(model=model, time=t)
    left, middle, right, end = radius[test], state[test], truth[test], prediction[test]
    scales = {
        "raw": np.ones(test.sum()),
        "step_only": np.full(test.sum(), best_scale(nprod[train].sum(), d2[train].sum())),
        "oracle": best_scale(nprod[test], d2[test]),
    }
    for name, input_values in candidate_features.items():
        candidates = fit_scales(input_values, nprod, d2, fit, selection, NEIGHBORS)
        losses = {k: np.mean((disp[selection] * values - true_disp[selection])**2)
                  for k, values in candidates.items()}
        chosen = min(losses, key=losses.get)
        selection_record[f"{name}_k"] = chosen
        selection_record.update({f"{name}_mse_k{k}": losses[k] for k in NEIGHBORS})
        scales[name] = fit_scales(input_values, nprod, d2, train, test, (chosen,))[chosen]
    assert np.all(scales["oracle"] >= 1)
    errors = {name: score(left, middle, right, end, scale, step) for name, scale in scales.items()}
    assert all(np.all(errors["oracle"]["endpoint"] <= result["endpoint"] + 1e-10)
               for result in errors.values())
    regimes = {
        "reverse": nprod[test] <= 0,
        "short_prediction": abs(disp[test]) < 0.05,
        "short_truth": abs(true_disp[test]) < 0.05,
        "degenerate_prediction": d2[test] <= EPS,
    }
    rows = []
    for seed in TEST:
        group = seed_ids[test] == seed
        row = dict(model=model, time=t, seed=seed, n=int(group.sum()))
        for name in METHODS:
            for metric in METRICS:
                row[f"{name}_{metric}"] = errors[name][metric][group].mean()
            row[f"{name}_corrected"] = np.mean(scales[name][group] > 1 + 1e-9)
            row[f"{name}_at_floor"] = np.mean(scales[name][group] >= 1 / MIN_TIME - 1e-9)
            row[f"{name}_worse_raw"] = np.mean(
                errors[name]["endpoint"][group] > errors["raw"]["endpoint"][group] + 1e-12)
        for regime, matches in regimes.items():
            row[f"n_{regime}"] = int(np.sum(group & matches))
            for name in METHODS:
                row[f"{name}_{regime}_sse"] = errors[name]["endpoint"][group & matches].sum()
        rows.append(row)
    return rows, selection_record


def summarize(rows):
    summary = []
    for step in SNAPSHOTS:
        time = step / STEPS
        groups = [row for row in rows if row["time"] == time]
        entry = dict(time=time, n=sum(row["n"] for row in groups))
        for col in groups[0]:
            if col not in ("model", "time", "seed", "n"):
                values = [row[col] for row in groups]
                entry[col] = np.sum(values) if col.startswith("n_") or col.endswith("_sse") else np.mean(values)
        for metric in METRICS:
            left = f"with_x0_{metric}"
            for other in ("without_x0", "raw", "shuffled_x0"):
                right = f"{other}_{metric}"
                pairs = np.array([np.mean([row[left] - row[right] for row in groups if row["seed"] == seed])
                                  for seed in TEST])
                delta = pairs.mean()
                half = student.ppf(0.975, len(pairs) - 1) * pairs.std(ddof=1) / np.sqrt(len(pairs))
                entry[f"{metric}_delta_{other}"] = delta
                entry[f"{metric}_delta_{other}_lo"] = delta - half
                entry[f"{metric}_delta_{other}_hi"] = delta + half
                entry[f"{metric}_delta_{other}_seeds_won"] = int((pairs < 0).sum())
        summary.append(entry)
    return summary


def main(args):
    start = time.perf_counter()
    torch.set_num_threads(2)
    noise = np.stack([np.random.default_rng(seed).standard_normal((N, 2)) for seed in SEEDS])
    radius_by_seed = np.linalg.norm(noise, axis=2)
    shuffled_radius = np.concatenate([np.random.default_rng(seed + 20000).permutation(row)
                                      for seed, row in zip(SEEDS, radius_by_seed)])
    radius = radius_by_seed.ravel()
    truth = radii(-np.expm1(-radius**2 / 2))[1]
    seed_ids = np.repeat(SEEDS, N)
    rows, selection, weights, ordering = [], [], [], []
    prior = json.loads(args.oracle_meta.read_text(encoding="utf8"))
    assert prior["sample_seeds"] == list(TEST)
    assert prior["n"] == N and prior["steps"] == STEPS and prior["snap_steps"] == list(SNAPSHOTS)
    source = {row["seed"]: row["sha256"] for row in prior["weights"]}
    heldout = np.flatnonzero(np.isin(seed_ids, TEST))
    sort_by_radius = heldout[np.argsort(radius[heldout])]
    for i in range(1, 4):
        path = args.weights_root / f"x1-low-v{i}" / "field.pt"
        model = 112099 + i
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == source[model]
        weights.append(dict(model=model, path=str(path), sha256=digest))
        for step, (state, prediction) in snapshots(load_field(path), radius).items():
            table, chosen = measure(model, step, radius, shuffled_radius, state, prediction, truth, seed_ids)
            rows.extend(table)
            selection.append(chosen)
            current_diffs = np.diff(abs(state[sort_by_radius]))
            ordering.append(dict(model=model, time=step / STEPS, adjacent=len(current_diffs),
                                 radius_order_reversals=int(np.sum(current_diffs < 0)),
                                 radius_order_ties=int(np.sum(current_diffs == 0))))
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "paired.csv", rows)
    dump(args.out / "summary.csv", summary)
    dump(args.out / "locked.csv", selection)
    dump(args.out / "ordering.csv", ordering)
    meta = dict(weights=weights, fit_seeds=list(CAL[:-1]), selection_seed=VALIDATION,
                final_calibration_seeds=list(CAL), test_seeds=list(TEST), points_per_seed=N,
                device="cpu", torch=str(torch.__version__), numpy=np.__version__,
                threads=torch.get_num_threads(), euler_calls_per_trajectory=STEPS,
                extra_backbone_calls=0, snapshots=list(SNAPSHOTS), min_time=MIN_TIME,
                neighbor_candidates=list(NEIGHBORS), prior_oracle=str(args.oracle_meta),
                seconds=time.perf_counter() - start)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--oracle-meta", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, default=Path(".tmp"))
    main(parser.parse_args())
