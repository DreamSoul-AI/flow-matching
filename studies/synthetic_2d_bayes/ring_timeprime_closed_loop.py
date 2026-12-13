"""Run locked, separately calibrated T prime estimators inside frozen Ring samplers."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import t as student
import torch

from benchmark_fields import reference
from benchmark_low_nfe import solver
from eval_clock_mmd import dump, mmd, target
from low_nfe_ring import load_field
from timeprime_mle_benchmark import (FIT, FRESH_TEST, SAMPLE_COUNT, SNAPSHOTS, STEPS, VALIDATE, dataset,
                                     fit, guarded, infer, learned_ring, noise, scale_readouts, select)


METHODS = ("euler", "ab2", "calibrated")
METRICS = ("mmd_u", "mmd_v", "radial_w1", "paired_mse")


def init_calibrator(path, source):
    # Rebuild the small estimator with calibration data only, then verify the recorded lock.
    calibration = (*FIT, *VALIDATE)
    origin = noise(calibration)
    samples, endpoint, _ = learned_ring(path, origin)
    data = dataset(samples, origin, endpoint, calibration)
    model, fit_record = fit([data], True, 163206)
    expected = source["mle_with_x0"]
    assert fit_record["chosen"] == expected["chosen"]
    for step, nll in fit_record["validation_nll"].items():
        np.testing.assert_allclose(nll, expected["validation_nll"][str(step)], rtol=0, atol=2e-6)
    validation = select(data, VALIDATE)
    probs = infer(model, validation)
    actual = {}
    guarded(model, validation, validation, probs, actual)
    locked = source["decisions"]["mle_with_x0"]
    assert actual.keys() == locked.keys() == {str(step / STEPS) for step in SNAPSHOTS}
    for t, choice in locked.items():
        assert (actual[t]["readout"], actual[t]["strength"]) == (choice["readout"], choice["strength"])
        np.testing.assert_allclose(actual[t]["validation_mse"], choice["validation_mse"], rtol=0, atol=2e-6)
    return model, {int(float(t) * STEPS): choice for t, choice in locked.items()}


@torch.inference_mode()
def closed_loop(net, radius, origin, direction, calibrator, choices, audit=None):
    state = radius
    for step in range(STEPS):
        t = step / STEPS
        prediction = net(state, torch.full_like(state, t))
        scale = np.ones(len(radius)) if audit is not None else None
        choice = choices.get(step)
        if choice is not None and choice["strength"]:
            if audit is not None:
                start = time.perf_counter()
            feature = np.column_stack((np.full(len(radius), t), state.numpy() * direction,
                                       prediction.numpy() * direction, origin))
            probs = infer(calibrator, {"feature": feature})
            posterior_scale = scale_readouts(probs)[choice["readout"]]
            scale = 1 + choice["strength"] * (posterior_scale - 1)
            adjusted = radius.numpy()[:, 0] + scale * (prediction.numpy()[:, 0] - radius.numpy()[:, 0])
            corrected = torch.from_numpy(adjusted[:, None].astype(np.float32))
            if audit is not None:
                audit["head_s"] += time.perf_counter() - start
                audit["head_calls"] += 1
                assert np.isfinite(scale).all() and np.all((scale >= 1 - 1e-10) & (scale <= 20 + 1e-10))
        else:
            corrected = prediction
        if audit is not None:
            audit["scale"].append(scale)
        state = state + (corrected - state) / (STEPS * (1 - t))
    return state


def run_with_trace(net, radius, run):
    audit = {"state": [], "scale": [], "head_s": 0., "head_calls": 0}

    def count(_, args):
        state, t = args
        audit["state"].append(state[:, 0].numpy().copy())
        np.testing.assert_allclose(t.numpy(), (len(audit["state"]) - 1) / STEPS, atol=0, rtol=0)

    handle = net.register_forward_pre_hook(count)
    try:
        final = run(audit)
    finally:
        handle.remove()
    assert len(audit["state"]) == STEPS
    np.testing.assert_array_equal(audit["state"][0], radius[:, 0].numpy())
    assert torch.isfinite(final).all() and np.isfinite(audit["state"]).all()
    audit["state"] = np.vstack([*audit["state"], final[:, 0].numpy()])
    if audit["scale"]:
        audit["scale"] = np.vstack(audit["scale"])
    return final.numpy()[:, 0].astype(float), audit


def elapsed(run):
    durations = []
    for _ in range(5):
        start = time.perf_counter()
        run(None)
        durations.append(time.perf_counter() - start)
    return float(np.median(durations))


def summarize(rows):
    models = sorted({row["model"] for row in rows})
    record = []
    for model in (*models, "pooled"):
        selected = [row for row in rows if row["model"] == model or model == "pooled"]
        for method in METHODS:
            group = [row for row in selected if row["method"] == method]
            means = {metric: np.mean([row[metric] for row in group])
                     for metric in (*METRICS, "radius_mean", "radius_std", "radius_p05", "radius_p95")}
            record.append(dict(model=model, method=method, **means))
    paired = []
    for model in (*models, "pooled"):
        selected = [row for row in rows if row["model"] == model or model == "pooled"]
        seeds = sorted({row["seed"] for row in selected})
        lookup = {(row["model"], row["seed"], row["method"]): row for row in selected}
        for control in ("euler", "ab2"):
            for metric in METRICS:
                models_selected = models if model == "pooled" else [model]
                diff = np.array([np.mean([lookup[m, seed, "calibrated"][metric] - lookup[m, seed, control][metric]
                                         for m in models_selected]) for seed in seeds])
                half = student.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                paired.append(dict(model=model, control=control, metric=metric, delta=diff.mean(),
                                   lo=diff.mean() - half, hi=diff.mean() + half, wins=int(np.sum(diff < 0)),
                                   seeds=len(seeds)))
    return record, paired


@torch.inference_mode()
def evaluate(model, net, calibrator, choices, origins, refs, seeds):
    num = len(origins)
    radii = np.linalg.norm(origins, axis=1, keepdims=True)
    direction = origins / radii
    radius = torch.tensor(radii, dtype=torch.float32)
    expected, _ = reference("ring", radii)
    expected = expected[:, 0]
    operations = {
        "euler": lambda audit: solver(net, radius, STEPS, "euler"),
        "ab2": lambda audit: solver(net, radius, STEPS, "ab2"),
        "calibrated": lambda audit: closed_loop(net, radius, origins, direction, calibrator, choices, audit),
    }
    calibrated_off = closed_loop(net, radius, origins, direction, calibrator, {})
    torch.testing.assert_close(calibrated_off, operations["euler"](None), rtol=0, atol=0)
    outputs, traces, timings = {}, {}, []
    for method, run in operations.items():
        final, audit = run_with_trace(net, radius, run)
        outputs[method], traces[method] = final, audit
        timings.append(dict(model=model, method=method, n=num, backbone_calls=STEPS, head_calls=audit["head_calls"],
                            rollout_median_ms=elapsed(run) * 1000, instrumented_head_ms=audit["head_s"] * 1000))

    closed, plain = traces["calibrated"], traces["euler"]
    active = [step for step, choice in choices.items() if choice["strength"] > 0]
    assert closed["head_calls"] == len(active)
    if active:
        np.testing.assert_array_equal(closed["state"][:min(active) + 1], plain["state"][:min(active) + 1])
        assert np.any(closed["state"][min(active) + 1:STEPS] != plain["state"][min(active) + 1:STEPS])

    scores, stages, failures = [], [], []
    for index, seed in enumerate(seeds):
        batch = slice(index * SAMPLE_COUNT, (index + 1) * SAMPLE_COUNT)
        ref = refs[seed]
        true_radius = np.linalg.norm(ref, axis=1)
        for method in METHODS:
            values = outputs[method][batch]
            u, v = mmd(values[:, None] * direction[batch], ref)
            absolute = abs(values)
            scores.append(dict(model=model, seed=seed, method=method, n=len(values),
                               mmd_u=u, mmd_v=v, radius_mean=absolute.mean(), radius_std=absolute.std(),
                               radius_p05=np.quantile(absolute, .05), radius_p95=np.quantile(absolute, .95),
                               radial_w1=abs(np.sort(absolute) - np.sort(true_radius)).mean(),
                               paired_mse=np.mean((values - expected[batch])**2)))
        for step in SNAPSHOTS:
            scale = closed["scale"][step, batch]
            current = closed["state"][step, batch]
            baseline = plain["state"][step, batch]
            stages.append(dict(model=model, seed=seed, t=step / STEPS, readout=choices[step]["readout"],
                               strength=choices[step]["strength"], scaled=np.mean(scale > 1.001),
                               min_effective_tprime=1 / scale.max(),
                               current_vs_euler_rmse=np.sqrt(np.mean((current - baseline)**2)),
                               signed_negative=np.sum(current < 0)))
    deltas = (outputs["calibrated"] - expected)**2 - (outputs["euler"] - expected)**2
    for rank, index in enumerate(np.argsort(deltas)[-5:][::-1], start=1):
        for step in range(STEPS + 1):
            failures.append(dict(model=model, rank=rank, seed=seeds[index // SAMPLE_COUNT],
                                 sample=index % SAMPLE_COUNT, step=step, t=step / STEPS,
                                 x0_radius=radii[index, 0], target_radius=expected[index],
                                 euler_radius=plain["state"][step, index],
                                 ab2_radius=traces["ab2"]["state"][step, index],
                                 calibrated_radius=closed["state"][step, index],
                                 effective_tprime=1 / closed["scale"][step, index] if step < STEPS else "",
                                 final_paired_mse_increase=deltas[index]))
    return scores, stages, failures, timings


def main(args):
    start = time.perf_counter()
    torch.set_num_threads(2)
    prior = json.loads(args.lock.read_text(encoding="utf8"))
    assert prior["fit_seeds"] == list(FIT) and prior["validation_seeds"] == list(VALIDATE)
    assert prior["test_seeds"] == list(FRESH_TEST) and prior["samples_per_seed"] == SAMPLE_COUNT
    assert prior["snapshots"] == list(SNAPSHOTS) and prior["shared_calls"] == STEPS
    seeds = prior["test_seeds"]
    origins = noise(seeds)
    refs = {seed: target("ring", seed + 10000)[:SAMPLE_COUNT] for seed in seeds}
    rows, stages, failures, timings = [], [], [], []
    for i, (name, source) in enumerate(prior["checkpoints"].items(), start=112100):
        path = Path(source["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
        estimator, choices = init_calibrator(path, prior["locked"][name])
        scores, stage, failed, costs = evaluate(i, load_field(path), estimator, choices, origins, refs, seeds)
        rows.extend(scores)
        stages.extend(stage)
        failures.extend(failed)
        timings.extend(costs)
        print(f"{i}: verified lock and completed all three closed rollouts", flush=True)
    summary, paired = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    for file, table in (("by_seed", rows), ("summary", summary), ("paired_deltas", paired),
                        ("stage", stages), ("failure_paths", failures), ("runtime", timings)):
        dump(args.out / f"{file}.csv", table)
    meta = dict(lock=str(args.lock), weights=prior["checkpoints"], seed_reference_offset=10000,
                fit_seeds=FIT, validation_seeds=VALIDATE, test_seeds=seeds, samples_per_seed=SAMPLE_COUNT,
                snapshots=SNAPSHOTS, step_count=STEPS, torch=str(torch.__version__), numpy=np.__version__,
                cpu_threads=torch.get_num_threads(), seconds=time.perf_counter() - start)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    main(parser.parse_args())
