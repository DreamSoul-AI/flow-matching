"""Test cache payloads and variable-step AB2 at the same exact refresh knots."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from cache_refresh_benchmark import JiTBranchCache, forecaster
from monotone_baseline_preflight import integrate
from next_query_budget import step, tail
from preview_endpoints import CHECKPOINT_SHA, GRID, LABELS, as_image, load_model, predict_endpoint


CALIBRATION = (169300, 169900)
HOLDOUT = tuple(range(169910, 169930))
PAYLOADS = ("tacache", "taylor", "spectrum")
CFG = 3
EPS = 1e-8


def setup_grid(lock):
    coarse = lock["plans"]["ab2_velocity_density"]["grid"]
    dense = sorted([*coarse, *((a+b)*.5 for a, b in zip(coarse[:-1], coarse[1:]))])
    widths = np.diff([GRID[15], *dense])
    ratios = widths[1:]/widths[:-1]
    assert len(coarse) == 17 and len(dense) == 33 and dense[::2] == coarse
    assert abs(max(ratios)) <= 2 and min(ratios) > 0
    return coarse, dense


def cpu_check(coarse, dense):
    fn = lambda x, t: (2*t+3, 2)
    for grid in (coarse, dense):
        answer, trace = integrate(0., 4., 2*GRID[15]+3, grid, ["ab2"]*(len(grid)-1), fn)
        np.testing.assert_allclose(answer, 2.25, atol=1e-12, rtol=0)
        assert len(trace) == len(grid)-2
    # Test the signed perturbation and the coefficient ratio on every interval.
    for old_t, t, next_t in zip([GRID[15], *dense], dense, dense[1:]):
        h, r = next_t-t, (next_t-t)/(t-old_t)
        previous, current, e_prev, e_cur = 1., 2., -.013, .021
        clean = h*((1+r/2)*current-r/2*previous)
        changed = h*((1+r/2)*(current+e_cur)-r/2*(previous+e_prev))
        np.testing.assert_allclose(changed-clean, h*((1+r/2)*e_cur-r/2*e_prev), atol=1e-12, rtol=0)
    times = (.49, .5, .536)
    history = [(t, torch.tensor([2+3*t+t*t], dtype=torch.float32)) for t in times]
    expected = torch.tensor([2+3*.55+.55**2], dtype=torch.float32)
    torch.testing.assert_close(taylor(history, .55, 2), expected, atol=2e-6, rtol=0)
    a = torch.tensor([1., 2., -1.]).reshape(1, 3, 1, 1)
    b = torch.tensor([2., 0., 3.]).reshape(1, 3, 1, 1)
    torch.testing.assert_close((normalized(perp(a, b))*b).sum(), torch.zeros(()), atol=2e-6, rtol=0)
    assert torch.isfinite(normalized(perp(b, b))).all()
    check_cache_paths(dense)


def rms(x):
    return x.square().mean((1, 2, 3), keepdim=True).sqrt()


def perp(x, axis):
    scale = (x*axis).sum((1, 2, 3), keepdim=True) / axis.square().sum((1, 2, 3), keepdim=True).clamp_min(EPS)
    return x-scale*axis


def normalized(x):
    return x/rms(x).clamp_min(EPS)


def taylor(history, time, order):
    newest, latest = history[-1]
    older, past = history[-2]
    dt = time-newest
    slope = (latest.float()-past.float())/(newest-older)
    prediction = latest.float()+dt*slope
    if order == 2 and len(history) >= 3:
        oldest, old = history[-3]
        earlier = (past.float()-old.float())/(older-oldest)
        curvature = (slope-earlier)/(newest-oldest)
        prediction = prediction+dt*(time-older)*curvature
    return prediction.to(latest.dtype)


def midpoint(cache, seed):
    noise = torch.randn((cache.batch, 3, 256, 256), generator=torch.Generator().manual_seed(seed))
    return midpoint_from_noise(cache, noise.cuda())


def midpoint_from_noise(cache, state):
    history = []
    calls = 0
    for i, time in enumerate(GRID[:17]):
        if i >= 15:
            images = torch.cat((state, state))
            raw, _, hidden = cache.trunk(images, time)
            velocity = (raw-images)/max(1-time, .05)
            history.append((time, hidden, velocity))
            endpoint = cache.guide(raw)
            count = 2
        else:
            endpoint, count = predict_endpoint(cache.model, state, cache.labels[:cache.batch], time, CFG)
        calls += count
        if i < 16:
            state = step(state, endpoint, time, GRID[i+1])
    assert calls == 30
    return state, endpoint, history


def fit_tacache(cache, middles, grid):
    profiles = []
    for state, endpoint, history in middles:
        previous = history[-1][2]
        records = {}
        for i in range(1, len(grid)-1):
            t = grid[i]
            state = step(state, endpoint, grid[i-1], t)
            images = torch.cat((state, state))
            raw, _, _ = cache.trunk(images, t)
            current = (raw-images)/max(1-t, .05)
            ratio = torch.log(rms(current).clamp_min(EPS)/rms(previous).clamp_min(EPS))
            angle = rms(perp(current-previous, previous))/rms(previous).clamp_min(EPS)
            if i % 2:
                records[i] = (ratio.flatten().tolist(), angle.flatten().tolist())
            endpoint, previous = cache.guide(raw), current
        profiles.append(records)
    return {i: tuple(np.median(np.asarray([rows[i][d] for rows in profiles]).reshape(-1, 2, 6), axis=(0, 2)).tolist()
                     for d in range(2)) for i in profiles[0]}


def apply_ab2(state, current, previous, h, prev_h):
    r = h/(2*prev_h)
    return state + h*((1+r)*current-r*previous)


def cache_tail(cache, middle, grid, payload, ab2=False, true_history=False, geometry=None,
               order=1, diagnose=False):
    state, _, anchor_history = middle
    if state.is_cuda:
        torch.cuda.synchronize()
    started = perf_counter()
    history = list(anchor_history)
    current = cache.guide(history[-1][2])
    previous = cache.guide(history[-2][2])
    last_t, last_actual = history[-1][0], current
    earlier_t, earlier_actual = history[-2][0], previous
    prev_h, full, predicted, fallback, degeneration = grid[0]-GRID[15], [], [], 0, 0
    diagnostics = []
    prior_error = torch.zeros_like(current) if diagnose else None
    work = []
    for i, (t, following) in enumerate(zip(grid[:-1], grid[1:])):
        h = following-t
        error = torch.zeros_like(current) if diagnose else None
        if i:
            images = torch.cat((state, state))
            if i % 2 == 0:
                raw, _, hidden = cache.trunk(images, t)
                v = (raw-images)/max(1-t, .05)
                history = [*history, (t, hidden, v)][-8:]
                current = cache.guide(v)
                earlier_t, earlier_actual = last_t, last_actual
                last_t, last_actual = t, current
                full.append(t)
            else:
                profile_cuda = state.is_cuda and not diagnose
                if profile_cuda:
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                if payload == "tacache":
                    latest, prev = history[-1][2], history[-2][2]
                    candidate = perp(perp(latest-prev, prev), latest)
                    if diagnose:
                        degeneration += int((rms(candidate) <= EPS).sum().item())
                    log_scale, angle = (latest.new_tensor(values).repeat_interleave(cache.batch).view(-1, 1, 1, 1)
                                        for values in geometry[i])
                    branch = log_scale.exp()*latest + angle*rms(latest)*normalized(candidate)
                    current = cache.guide(branch)
                else:
                    features = [(key, hidden) for key, hidden, _ in history]
                    if payload == "spectrum" and len(features) >= 4:
                        hidden = forecaster(features, t)
                    else:
                        if payload == "spectrum" or (order == 2 and len(features) < 3):
                            fallback += 1
                        hidden = taylor(features, t, order if payload == "taylor" else 1)
                    x1 = cache.head(images, t, features=hidden)
                    current = (cache.guide(x1)-state)/max(1-t, .05)
                if profile_cuda:
                    end.record()
                    work.append((begin, end))
                predicted.append(t)
                if diagnose:
                    raw, _, _ = cache.trunk(images, t)
                    verified = (cache.guide(raw)-state)/max(1-t, .05)
                    error = current-verified
            if diagnose:
                weighted = h*((1+h/(2*prev_h))*error-h/(2*prev_h)*prior_error)
                diagnostics.append(dict(t=t, inferred=bool(i % 2), r=h/prev_h,
                                        velocity_error=float(rms(error).mean()),
                                        inherited_velocity_error=float(rms(prior_error).mean()),
                                        ab2_update_error=float(rms(weighted).mean()),
                                        euler_update_error=float(h*rms(error).mean())))
        if ab2:
            if true_history:
                prev = last_actual if t > last_t else earlier_actual
                width = t-last_t if t > last_t else t-earlier_t
                assert width > 0
                state = apply_ab2(state, current, prev, h, width)
            else:
                state = apply_ab2(state, current, previous, h, prev_h)
        else:
            state = state+h*current
        previous, prev_h, prior_error = current, h, error
    if state.is_cuda:
        torch.cuda.synchronize()
    assert len(full) == 15 and len(predicted) == 16
    return state, dict(s=full[0], total_nfe=60, full_times=full, cached_times=predicted,
                       seconds=perf_counter()-started, cache_ms=sum(a.elapsed_time(b) for a, b in work),
                       early_extrapolator_fallback_steps=fallback, calibration_degenerate_directions=degeneration,
                       diagnostics=diagnostics)


def check_cache_paths(dense):
    class ConstantVelocityCache:
        batch = 1

        @staticmethod
        def guide(branches):
            return branches[:1]

        @staticmethod
        def trunk(images, t):
            features = torch.ones((2, 1, 1), dtype=images.dtype)
            return images+max(1-t, .05), features, features

        @staticmethod
        def head(images, t, features):
            return images+max(1-t, .05)*features.reshape(2, 1, 1, 1)

    state = torch.zeros((1, 3, 1, 1))
    history = [(t, torch.ones((2, 1, 1)), torch.ones((2, 3, 1, 1))) for t in (GRID[15], .5)]
    middle = state, state+.5, history
    geometry = {i: ((0., 0.), (0., 0.)) for i in range(1, len(dense)-1, 2)}
    for payload in PAYLOADS:
        for ab2, measured in ((False, False), (True, False), (True, True)):
            # Spectrum's regularized fit shrinks constants. Its path should stay finite and carry the same counts.
            final, plan = cache_tail(ConstantVelocityCache(), middle, dense, payload, ab2, measured,
                                     geometry, order=2, diagnose=True)
            assert plan["total_nfe"] == 60 and len(plan["cached_times"]) == 16 and len(plan["diagnostics"]) == 31
            if payload == "spectrum":
                assert torch.isfinite(final).all() and plan["early_extrapolator_fallback_steps"] == 2
            else:
                torch.testing.assert_close(final, state+.5, atol=2e-6, rtol=0)


def reference(cache, middle, factor):
    state, endpoint, _ = middle
    grid = tuple(np.linspace(.5, 1., 16*factor, endpoint=False)[1:])
    picture, cost = tail(cache.model, cache.labels[:cache.batch], state, endpoint, .5, grid, CFG)
    assert cost == 2*(16*factor-1)
    return picture


@torch.inference_mode()
def run(args, lock, coarse, dense):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, code_sha = load_model(args.checkpoint_dir)
    labels = torch.tensor([x[0] for x in LABELS], device="cuda")
    cache = JiTBranchCache(model, labels)
    records = []
    try:
        middles = [midpoint(cache, seed) for seed in CALIBRATION]
        geometry = fit_tacache(cache, middles, dense)
        losses, diagnostic = {}, []
        for seed, middle in zip(CALIBRATION, middles):
            target = reference(cache, middle, 8).astype(np.float32)
            for name, order in (("tacache", 1), ("taylor", 1), ("taylor", 2), ("spectrum", 1)):
                final, plan = cache_tail(cache, middle, dense, name, geometry=geometry, order=order, diagnose=True)
                value = np.abs(as_image(final).astype(np.float32)-target).mean()/255 if torch.isfinite(final).all() else 1.
                losses.setdefault(f"{name}_{order}", []).append(float(value))
                diagnostic.extend(dict(seed=seed, payload=name, order=order, **row) for row in plan["diagnostics"])
        order = min((1, 2), key=lambda x: np.mean(losses[f"taylor_{x}"]))
        locked_loss = {key: float(np.mean(losses[f"{key}_{order if key == 'taylor' else 1}"])) for key in PAYLOADS}
        chosen = sorted(PAYLOADS, key=locked_loss.get)[:2]
        (args.out / "lock.json").write_text(json.dumps(dict(calibration=CALIBRATION, holdout=HOLDOUT, taylor_order=order,
            calibration_losses=losses, selected=chosen, geometry=geometry, diagnostic=diagnostic), indent=2), encoding="utf8")
        print(f"Calibration locked Taylor order {order}; AB2 compositions: {chosen}", flush=True)
        for seed in HOLDOUT:
            middle = midpoint(cache, seed)
            state, _, history = middle
            pictures = {"reference": reference(cache, middle, 16), "reference_half": reference(cache, middle, 8)}
            plans = {}

            def velocity_at(x, t):
                endpoint, nfe = predict_endpoint(model, x, labels, t, CFG)
                return (endpoint-x)/max(1-t, .05), nfe

            torch.cuda.synchronize()
            clock = perf_counter()
            output, trace = integrate(state, cache.guide(history[-1][2]), cache.guide(history[-2][2]),
                                      coarse, ["ab2"]*16, velocity_at)
            torch.cuda.synchronize()
            count = sum(row["nfe"] for row in trace)
            assert count == 30 and torch.isfinite(output).all()
            plans["ab2_density"] = dict(s=coarse[1], total_nfe=60, full_times=coarse[1:-1], cached_times=[],
                                        seconds=perf_counter()-clock, cache_ms=0.)
            pictures["ab2_density"] = as_image(output)
            cases = [(name, "euler", False, False) for name in PAYLOADS]
            cases += [(name, "ab2", True, False) for name in chosen]
            cases += [(name, "ab2_measured_history", True, True) for name in chosen]
            failed = []
            for name, solver, use_ab2, measured in cases:
                final, plan = cache_tail(cache, middle, dense, name, ab2=use_ab2, true_history=measured,
                                         geometry=geometry, order=order if name == "taylor" else 1)
                key = f"{name}_{solver}"
                if torch.isfinite(final).all():
                    assert plan["full_times"] == coarse[1:-1]
                    pictures[key] = as_image(final)
                    plans[key] = plan
                else:
                    failed.append(key)
            file = f"seed-{seed}.npz"
            np.savez(args.out / file, **pictures)
            records.append(dict(file=file, seed=seed, t=.5, split="holdout", candidate_plans=plans, failed=failed))
            (args.out / "completed-seeds.json").write_text(json.dumps(records, indent=2), encoding="utf8")
            print(f"JiT composition: seed {seed}, {len(plans)} finite, {len(failed)} failed", flush=True)
    finally:
        cache.close()
    (args.out / "metadata.json").write_text(json.dumps(dict(labels=LABELS, runs=records, cfg=CFG,
        weight_sha256=CHECKPOINT_SHA, code_sha256=code_sha, device=torch.cuda.get_device_name(),
        coarse=coarse, dense=dense, reference_nfe={8: 284, 16: 540}), indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--monotone-lock", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    lock = json.loads(args.monotone_lock.read_text(encoding="utf8"))
    assert lock["weight_sha256"] == CHECKPOINT_SHA and not (set(CALIBRATION) & set(HOLDOUT))
    coarse, dense = setup_grid(lock)
    cpu_check(coarse, dense)
    if args.preflight:
        print(f"Linear-field, signed-error, feature extrapolation and velocity orthogonality checks passed; {len(HOLDOUT)*6} new pairs")
    else:
        if not args.out or not args.checkpoint_dir:
            parser.error("generation requires --out and --checkpoint-dir")
        run(args, lock, coarse, dense)
