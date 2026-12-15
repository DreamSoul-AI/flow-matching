"""Check fixed-budget monotone JiT baselines, and replay them when GPU use is authorized."""

import argparse
import hashlib
import json
from pathlib import Path

ANCHOR = .5
PRIOR = 15 / 32
FLOOR = .05
CFG = 3
PREFIX_NFE = 30
FUTURE_QUERIES = 15


def integrate(state, current, previous, grid, methods, velocity_at):
    """The velocity at the anchor is already available. Report every new evaluation."""
    trace = []

    def query(at_state, time, role):
        velocity, nfe = velocity_at(at_state, time)
        trace.append(dict(t=time, role=role, nfe=nfe))
        return velocity

    last_step = grid[0] - PRIOR
    for index, (left, right, method) in enumerate(zip(grid[:-1], grid[1:], methods, strict=True)):
        h = right - left
        if index:
            current = query(state, left, "current")
        if method == "ab2":
            weight = h / (2 * last_step)
            state = state + h * ((1 + weight) * current - weight * previous)
        elif method == "heun":
            predicted = state + h * current
            following = query(predicted, right, "corrector")
            state = state + h * .5 * (current + following)
        else:
            state = state + h * current
        previous, last_step = current, h
    return state, trace


def calibration_grid(paths, preview):
    """Use only the previous calibration seed's observed speed-change profile."""
    import numpy as np

    with np.load(paths) as data:
        t = data["current_t"]
        np.testing.assert_array_equal(t, np.arange(32) / 32)
        states = data["cfg3"][16:]
    forecasts = np.load(preview / "endpoint_cfg3.npy", mmap_mode="r")[16:]
    scale = np.maximum(1 - t[16:], FLOOR).astype(np.float32).reshape(-1, 1, 1, 1, 1)
    velocities = (forecasts - states) / scale
    rates = np.sqrt(np.mean(np.diff(velocities, axis=0)**2, axis=(2, 3, 4))) * 32
    profile = np.median(rates, axis=1)
    if not (np.isfinite(profile).all() and np.median(profile) > 0):
        raise ValueError("Invalid calibration velocity profile")
    density = np.sqrt(np.clip(profile / np.median(profile), .25, 4.))
    midpoints = (t[16:-1] + t[17:]) / 2
    nodes = np.r_[ANCHOR, midpoints, 1.]
    density = np.r_[density[0], density, density[-1]]
    bins = np.diff(nodes) * (density[:-1] + density[1:]) / 2
    cumulative = np.r_[0., np.cumsum(bins)] / bins.sum()
    return dict(nodes=nodes.tolist(), density=density.tolist(), cumulative=cumulative.tolist(),
                velocity_change_rms=profile.tolist())


def make_plans(profile):
    import numpy as np

    plans = {}
    for name, steps, methods in (
        ("euler", 16, ["euler"] * 16),
        ("ab2", 16, ["ab2"] * 16),
        ("heun_matched", 9, ["euler"] + ["heun"] * 7 + ["euler"]),
        ("heun_official_cap", 8, ["heun"] * 7 + ["euler"]),
    ):
        for grid_type in ("uniform", "velocity_density"):
            if name == "heun_official_cap" and grid_type != "uniform":
                continue
            if grid_type == "uniform":
                grid = np.linspace(ANCHOR, 1., steps + 1)
            else:
                grid = np.interp(np.linspace(0., 1., steps + 1), profile["cumulative"], profile["nodes"])
            assert grid[0] == ANCHOR and grid[-1] == 1 and np.all(np.diff(grid) > 0)
            arm = f"{name}_{grid_type}"
            plans[arm] = dict(grid=grid.tolist(), methods=methods, grid_type=grid_type, steps=steps,
                              future_queries=steps - 1 + methods.count("heun"), method=name)
    return plans


def check_trace(plan, trace):
    expected = []
    for index, method in enumerate(plan["methods"]):
        if index:
            expected.append(dict(t=plan["grid"][index], role="current", nfe=2))
        if method == "heun":
            expected.append(dict(t=plan["grid"][index + 1], role="corrector", nfe=2))
    assert trace == expected and len(trace) == plan["future_queries"] <= FUTURE_QUERIES
    assert all(ANCHOR < row["t"] < 1 for row in trace)


def archive_manifest(path):
    import numpy as np

    info = json.loads((path / "metadata.json").read_text(encoding="utf8"))
    assert info["cfg"] == CFG and info["t"] == ANCHOR
    expected = {169300: "calibration", 169351: "holdout", 169352: "holdout", 169353: "holdout", 169354: "holdout"}
    assert {row["seed"]: row["split"] for row in info["runs"]} == expected
    for run in info["runs"]:
        assert run["used_nfe"] == PREFIX_NFE
        with np.load(path / run["file"]) as data:
            assert data["reference"].shape == data["reference_half"].shape == (6, 256, 256, 3)
    return info


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def preflight(args):
    import numpy as np

    info = archive_manifest(args.archive)
    preview = json.loads((args.preview / "meta.json").read_text(encoding="utf8"))
    assert preview["seed"] == 169300 and preview["weight_sha256"] == info["weight_sha256"]
    assert preview["classes"] == info["labels"]
    with np.load(args.replayed_states) as data, np.load(args.archive / "midpoint-169300.npz") as midpoint:
        np.testing.assert_allclose(midpoint["state"], data["cfg3"][16], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(midpoint["endpoint"], np.load(args.preview / "endpoint_cfg3.npy", mmap_mode="r")[16])
    profile = calibration_grid(args.replayed_states, args.preview)
    plans = make_plans(profile)
    for name, plan in plans.items():
        grid, methods = plan["grid"], plan["methods"]
        exact, trace = integrate(0., 4., 2*PRIOR+3, grid, methods, lambda state, t: (2*t+3, 2))
        euler_deficit = sum((b-a)**2 for a, b, method in zip(grid[:-1], grid[1:], methods, strict=True) if method == "euler")
        np.testing.assert_allclose(exact, 2.25 - euler_deficit, atol=1e-12, rtol=0)
        # For x' = x, a corrector at a predicted state and the next current evaluation see different states.
        probes = []

        def state_velocity(state, time):
            probes.append((time, state))
            return state, 2

        estimated, _ = integrate(1., 1., np.exp(PRIOR - ANCHOR), grid, methods, state_velocity)
        for first, second in zip(probes, probes[1:]):
            if first[0] == second[0]:
                assert first[1] != second[1]
        if name == "ab2_uniform":
            manual, previous = 1., np.exp(PRIOR - ANCHOR)
            for _ in methods:
                manual, previous = manual + (1.5 * manual - .5 * previous) / 32, manual
            np.testing.assert_allclose(estimated, manual, atol=1e-14, rtol=0)
        check_trace(plan, trace)
        plan.update(trace=trace, future_nfe=sum(row["nfe"] for row in trace),
                    total_nfe=PREFIX_NFE+sum(row["nfe"] for row in trace), linear_field_error=exact-2.25,
                    exponential_field_error=estimated-np.exp(.5), s=grid[1])
    lock = dict(plans=plans, profile=profile, split=[(row["seed"], row["split"]) for row in info["runs"]],
                cfg=CFG, weight_sha256=info["weight_sha256"], archive_sha256=sha(args.archive / "metadata.json"),
                calibration_state_sha256=sha(args.replayed_states),
                calibration_endpoint_sha256=sha(args.preview / "endpoint_cfg3.npy"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(lock, file, indent=2)
    for name, plan in plans.items():
        print(f"{name}: {plan['steps']} updates; {plan['future_queries']} new queries; {plan['total_nfe']} total NFE")


def generate(args):
    import torch
    import numpy as np

    from next_query_budget import step
    from preview_endpoints import CHECKPOINT_SHA, GRID, LABELS, as_image, load_model, predict_endpoint

    info = archive_manifest(args.archive)
    lock = json.loads(args.lock.read_text(encoding="utf8"))
    assert lock["archive_sha256"] == sha(args.archive / "metadata.json")
    assert lock["split"] == [[row["seed"], row["split"]] for row in info["runs"]]
    assert lock["weight_sha256"] == info["weight_sha256"] == CHECKPOINT_SHA
    assert info["labels"] == [list(pair) for pair in LABELS]
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, model_sha = load_model(args.checkpoint_dir)
    assert model_sha == info["code_sha256"]
    labels = torch.tensor([value for value, _ in LABELS], device="cuda")
    records = []
    with torch.inference_mode():
        for run in info["runs"]:
            seed = run["seed"]
            with np.load(args.archive / f"midpoint-{seed}.npz") as data:
                state = torch.from_numpy(data["state"]).cuda()
                velocity = (torch.from_numpy(data["endpoint"]).cuda() - state) / (1-ANCHOR)

            def velocity_at(at_state, t):
                endpoint, calls = predict_endpoint(model, at_state, labels, t, CFG)
                return (endpoint-at_state)/max(1-t, FLOOR), calls

            # The earlier velocity was not retained for the four held-out seeds. Replay the old prefix only.
            replay = torch.randn(state.shape, generator=torch.Generator().manual_seed(seed)).cuda()
            prefix_calls = 0
            for i, t in enumerate(GRID[:16]):
                endpoint, count = predict_endpoint(model, replay, labels, t, CFG)
                previous = (endpoint-replay)/max(1-t, FLOOR)
                replay = step(replay, endpoint, t, GRID[i+1])
                prefix_calls += count
            torch.testing.assert_close(replay, state, atol=1e-6, rtol=0)
            assert prefix_calls == PREFIX_NFE - 2
            with np.load(args.archive / run["file"]) as old:
                images = {key: old[key] for key in ("reference", "reference_half", "forward_uniform", "forward_ab2")}
            for name, plan in lock["plans"].items():
                final, trace = integrate(state, velocity, previous, plan["grid"], plan["methods"], velocity_at)
                check_trace(plan, trace)
                assert trace == plan["trace"] and torch.isfinite(final).all()
                images[name] = as_image(final)
            # Replay the original AB2 and keep the original Euler as a cached comparison.
            np.testing.assert_array_equal(images["ab2_uniform"], images["forward_ab2"])
            file = f"seed-{seed}.npz"
            np.savez(args.out / file, **images)
            candidates = dict(lock["plans"])
            for name in ("forward_uniform", "forward_ab2"):
                candidates[name] = dict(s=GRID[17], total_nfe=60)
            records.append(dict(file=file, seed=seed, split=run["split"], t=ANCHOR, candidate_plans=candidates,
                                prefix_recomputed_for_previous_velocity_nfe=prefix_calls))
            print(f"seed={seed}: {len(lock['plans'])} monotone candidates", flush=True)
    (args.out / "metadata.json").write_text(json.dumps(dict(labels=LABELS, runs=records, cfg=CFG,
        weight_sha256=CHECKPOINT_SHA, model_code_sha256=model_sha, lock_sha256=sha(args.lock)), indent=2), encoding="utf8")


def score(args):
    from score_next_query import dump, evaluate

    manifest = json.loads((args.generation / "metadata.json").read_text(encoding="utf8"))
    dump(args.out, evaluate(args.generation, manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("preflight")
    preparation.add_argument("--out", type=Path, required=True)
    preparation.add_argument("--archive", type=Path, required=True)
    preparation.add_argument("--preview", type=Path, required=True)
    preparation.add_argument("--replayed-states", type=Path, required=True)
    replay = sub.add_parser("generate")
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--archive", type=Path, required=True)
    replay.add_argument("--lock", type=Path, required=True)
    replay.add_argument("--checkpoint-dir", type=Path, required=True)
    scoring = sub.add_parser("score")
    scoring.add_argument("--out", type=Path, required=True)
    scoring.add_argument("--generation", type=Path, required=True)
    args = parser.parse_args()
    {"preflight": preflight, "generate": generate, "score": score}[args.command](args)
