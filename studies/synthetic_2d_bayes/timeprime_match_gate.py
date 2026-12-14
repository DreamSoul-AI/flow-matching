"""Frozen time-posterior calibration and held-out endpoint risk."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import rankdata, t as student
import torch

from eval_clock_mmd import dump
from ring_timeprime_x0 import best_scale
import timeprime_candidate_posterior as study
from timeprime_precision import reference_endpoint


CAL = tuple(range(167104, 167108))
TEST = tuple(range(167108, 167116))
SIZE = 384
MIN_PRECISION = .9
MIN_ORIGINS = 32


def read_states(dataset, seed, model_record, source, origin, path):
    backbone_path = Path(source["weights"])
    digest = hashlib.sha256(backbone_path.read_bytes()).hexdigest()
    assert digest == model_record["frozen_x1"] == source["sha256"]
    weights = torch.load(model_record["head"], map_location="cpu", weights_only=True)
    assert (weights["dataset"], weights["frozen_x1"], weights["tolerance"],
            weights["candidates"], weights["with_current_state"]) == (
                dataset, digest, study.RELATIVE_RADIUS, study.BINS, True)
    head = study.CandidateModel(len(weights["mean"]))
    head.load_state_dict(weights["weights"])
    if dataset == "ring":
        snapshots, _, _ = study.learned_ring(backbone_path, origin)
    else:
        backbone = torch.load(backbone_path, map_location="cpu", weights_only=True)
        assert backbone["seed"] == int(seed) and backbone["target"] == "paired_x1_vector"
        model = study.FlowMLP(backbone["hidden"])
        model.load_state_dict(backbone["weights"])
        snapshots = study.sampled_states(model.eval(), origin)

    inputs = np.concatenate([study.features(dataset, origin, estimate,
                                            np.full(len(origin), step / study.QUERY_STEPS), state)
                             for step, state, estimate in snapshots])
    raw, conditional, log_probs = study.infer((head.eval(), weights["mean"].numpy(),
                                              weights["std"].numpy()), inputs)
    log_odds = logsumexp(log_probs[:, :-1].astype(float), axis=1) - log_probs[:, -1]
    np.testing.assert_allclose(expit(log_odds), 1 - raw[:, -1], atol=2e-6)
    matched = np.concatenate([study.oracle_mass(path, estimate)[:, -1] == 0
                              for _, _, estimate in snapshots])
    times, _ = study.candidates(study.BINS)
    tprime = np.clip(times.numpy()[conditional.argmax(1)].astype(float), .05, 1)
    estimate = np.concatenate([prediction for _, _, prediction in snapshots])
    origin_id = np.tile(np.arange(len(origin)), len(snapshots))
    return log_odds, matched, tprime, estimate, origin_id


def calibrate(score, matched):
    mean = float(score.mean())
    scale = max(float(score.std()), 1e-6)
    x = (score - mean) / scale

    def objective(parameters):
        slope, offset = parameters
        v = slope * x + offset
        loss = np.mean(np.logaddexp(0, v) - matched * v) + 5e-5 * slope**2
        error = expit(v) - matched
        return loss, np.array([np.mean(error * x) + 1e-4 * slope, error.mean()])

    result = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B",
                      bounds=[(0, None), (None, None)])
    if not result.success:
        raise RuntimeError(result.message)
    slope, offset = map(float, result.x)
    return dict(mean=mean, scale=scale, slope=slope, offset=offset)


def calibrated(scores, parameters):
    return expit((scores - parameters["mean"]) / parameters["scale"] * parameters["slope"]
                 + parameters["offset"])


def lock_threshold(probability, matched, origin_id, precision=MIN_PRECISION):
    order = np.argsort(-probability, kind="stable")
    ordered = probability[order]
    endpoints = np.r_[ordered[1:] < ordered[:-1], True]
    _, first = np.unique(origin_id[order], return_index=True)
    new_origin = np.zeros(len(order), dtype=bool)
    new_origin[first] = True
    distinct_origins = np.cumsum(new_origin)
    matches = np.cumsum(matched[order])
    counts = np.arange(1, len(order) + 1)
    accepted = np.flatnonzero(endpoints & (distinct_origins >= MIN_ORIGINS) & (matches >= precision * counts))
    if not len(accepted):
        return dict(threshold=None, n=0, matches=0, origins=0)
    i = accepted[-1]
    return dict(threshold=float(ordered[i]), n=int(counts[i]), matches=int(matches[i]),
                origins=int(distinct_origins[i]))


def risk(estimate, target):
    error = estimate - target
    return np.einsum("ij,ij->i", error, error)


def safe_mean(values):
    return float(values.mean()) if len(values) else ""


def evaluate(dataset, network, record, source, origin, seed_by_origin, path, target):
    log_odds, matched, tprime, estimate, origin_id = read_states(
        dataset, network, record, source, origin, path)
    initial = origin[origin_id]
    reference = target[origin_id]
    seeds = seed_by_origin[origin_id]
    cal = np.isin(seeds, CAL)
    test = np.isin(seeds, TEST)
    assert np.all(cal ^ test)
    parameters = calibrate(log_odds[cal], matched[cal])
    confidence = calibrated(log_odds, parameters)
    locked = lock_threshold(confidence[cal], matched[cal], origin_id[cal])
    gate = confidence >= locked["threshold"] if locked["threshold"] is not None else np.zeros_like(matched)
    shift = (1 / tprime - 1)[:, None] * (estimate - initial)
    fit = cal & gate
    error = estimate[fit] - reference[fit]
    denominator = np.square(shift[fit]).sum()
    strength = float(np.clip(-np.sum(error * shift[fit]) / denominator, 0, 1)) if denominator else 0.
    lock = dict(calibration=parameters, gate=locked, endpoint_strength=strength,
                train_match_rate=float(matched[cal].mean()))

    raw_error = risk(estimate, reference)
    map_error = risk(estimate + shift, reference)
    disp = estimate - initial
    oracle_scale = best_scale(np.einsum("ij,ij->i", disp, reference - initial),
                              np.einsum("ij,ij->i", disp, disp))
    best_error = risk(initial + oracle_scale[:, None] * disp, reference)
    assert np.all(best_error <= np.minimum(raw_error, map_error) + 1e-9)
    full = np.ones_like(matched)
    actions = (
        ("always_map", full, map_error),
        ("raw_half_map", log_odds >= 0, map_error),
        ("calibrated_gate_map", gate, map_error),
        ("calibrated_gate_scaled", gate, risk(estimate + strength * shift, reference)),
        ("oracle_gate_map", matched, map_error),
        ("oracle_endpoint_if_matched", matched, best_error),
        ("oracle_endpoint_if_unmatched", ~matched, best_error),
        ("oracle_endpoint", full, best_error),
    )
    decisions, confidence_stats = [], []
    for seed in TEST:
        batch = seeds == seed
        match = matched[batch]
        positive = int(match.sum())
        negative = len(match) - positive
        rank = rankdata(log_odds[batch])
        auc = float((rank[match].sum() - positive * (positive + 1) / 2) / (positive * negative)) if positive and negative else ""
        confidence_stats.append(dict(dataset=dataset, model=network, seed=seed, n=len(match),
                                     matches=positive, auc=auc,
                                     raw_brier=float(np.mean((expit(log_odds[batch]) - match)**2)),
                                     calibrated_brier=float(np.mean((confidence[batch] - match)**2)),
                                     prevalence_brier=float(np.mean((lock["train_match_rate"] - match)**2))))
        for name, allowed, loss in actions:
            selected = batch & allowed
            effective = np.where(allowed, loss, raw_error)
            change = effective - raw_error
            decisions.append(dict(dataset=dataset, model=network, seed=seed, action=name,
                                  n=int(batch.sum()), matched=positive, accepted=int(selected.sum()),
                                  accepted_matched=int((selected & matched).sum()),
                                  rejected=int((batch & ~allowed).sum()),
                                  baseline_mse=float(raw_error[batch].mean()),
                                  action_mse=float(effective[batch].mean()),
                                  paired_delta=float(change[batch].mean()),
                                  accepted_baseline_mse=safe_mean(raw_error[selected]),
                                  accepted_action_mse=safe_mean(effective[selected]),
                                  accepted_worse=int((selected & (change > 1e-12)).sum())))
    return lock, decisions, confidence_stats


def summarize(rows):
    output = []
    keys = {(row["dataset"], row["model"], row["action"]) for row in rows}
    for dataset, model, action in sorted(keys):
        selected = [row for row in rows if (row["dataset"], row["model"], row["action"]) ==
                    (dataset, model, action)]
        n, accepted, matched, rejected = (sum(row[key] for row in selected)
                                          for key in ("n", "accepted", "accepted_matched", "rejected"))
        assert accepted + rejected == n and matched <= accepted
        paired = np.array([row["paired_delta"] for row in selected])
        half = student.ppf(.975, len(paired)-1) * paired.std(ddof=1) / np.sqrt(len(paired))
        before = np.mean([row["baseline_mse"] for row in selected])
        after = np.mean([row["action_mse"] for row in selected])
        output.append(dict(dataset=dataset, model=model, action=action, n=n,
                           accepted=accepted, accepted_matches=matched, accepted_rate=accepted/n,
                           matched_given_accept=matched/accepted if accepted else "",
                           rejected_rate=rejected/n,
                           baseline_mse=before, action_mse=after, paired_delta=paired.mean(),
                           delta_lo=paired.mean()-half, delta_hi=paired.mean()+half,
                           accepted_worse=sum(row["accepted_worse"] for row in selected)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--posterior-meta", required=True, type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(2)
    prior = json.loads(args.posterior_meta.read_text(encoding="utf8"))
    sources = json.loads(Path(prior["input_meta"]).read_text(encoding="utf8"))["models"]
    assert set(CAL).isdisjoint(TEST)
    assert set(CAL + TEST).isdisjoint([*prior["fit"], *prior["validation"], *prior["test"], *range(167100, 167104)])
    assert prior["with_current_state"] and prior["relative_radius"] == study.RELATIVE_RADIUS
    assert lock_threshold(np.array([.99, .99, .2]), np.ones(3, bool), np.arange(3))["threshold"] is None
    scores = np.repeat([.99, .2], MIN_ORIGINS)
    matches = scores == .99
    assert lock_threshold(scores, matches, np.arange(len(scores)))["threshold"] == .99
    origin = np.concatenate([np.random.default_rng(seed).normal(size=(SIZE, 2)) for seed in CAL + TEST])
    seed_by_origin = np.repeat(CAL + TEST, SIZE)
    all_rows, all_conf, config = [], [], {}
    for dataset in ("ring", "eight_modes", "grid9"):
        paths = study.reference_path(dataset, origin, prior["reference_steps"])
        target, reference_gap = reference_endpoint(dataset, origin)
        config[dataset] = dict(endpoint_reference_gap=reference_gap, models={})
        for network, record in prior["models"][dataset]["models"].items():
            lock, rows, stats = evaluate(dataset, network, record, sources[network], origin, seed_by_origin,
                                         paths, target)
            config[dataset]["models"][network] = lock
            all_rows.extend(rows)
            all_conf.extend(stats)
            print(dataset, network, lock["gate"], "strength", lock["endpoint_strength"], flush=True)

    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "by_seed.csv", all_rows)
    dump(args.out / "confidence_by_seed.csv", all_conf)
    dump(args.out / "summary.csv", summarize(all_rows))
    meta = dict(posterior=str(args.posterior_meta), calibration_seeds=CAL, test_seeds=TEST,
                origins_per_seed=SIZE, stages=6, precision=MIN_PRECISION, minimum_origins=MIN_ORIGINS,
                models=config, torch=str(torch.__version__), threads=torch.get_num_threads(),
                seconds=time.perf_counter() - start)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
