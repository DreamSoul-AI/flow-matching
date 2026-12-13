"""CPU-only Ring pilot: separate query-time calibration and next-grid decisions."""
import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import ndtri, softmax

K = 250
H = 1 / K
SIGMA = .08


@lru_cache
def quadrature(order):
    # Resolve the narrow peak near angle zero as t approaches one.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u = (nodes + 1) / 2
    theta = np.pi * u**3
    return np.cos(theta), np.sin(theta)**2, weights * u**2


def velocity(r, t, order):
    """Radial E[X1-X0 | Xt=x] for Gaussian noise and a uniform random ring direction."""
    if np.any(t < 0) or np.any(t >= 1):
        raise ValueError("Query outside [0,1)")
    c, s2, w = quadrature(order)
    x, t = r[:, None], t[:, None]
    a = 1 - t
    var = a*a + (SIGMA*t)**2
    residual = x*c - 2*t
    logp = -.5 * (residual**2 / var + (x/a)**2 * s2)
    weights = np.exp(logp - logp.max(axis=1, keepdims=True)) * w
    radial = c * (2 + (t*SIGMA**2 - a)*residual/var) - x*s2/a
    return (weights*radial).sum(axis=1) / weights.sum(axis=1)


def rollout(r0, alpha, beta, order=48, fixed=None, policy="budget", constant_query=False):
    r = r0.copy()
    t = np.zeros_like(r)
    last_z = r0
    times, offsets = [], []
    for i in range(K):
        # Current-state correction uses the previous extrapolation only.
        d = last_z - r0
        tau = np.divide(r - r0, d, out=t.copy(), where=np.abs(d) > 1e-8)
        offset = H/2 if constant_query else np.clip(tau - t, -H/2, H/2)
        query = np.clip(t + alpha*offset, 0, 1 - H/8)
        v = velocity(r, query, order)
        z = r + (1-query)*v
        # Fixed grids can be a common schedule or a paired replay control.
        if fixed is not None:
            nxt = np.broadcast_to(fixed[i], t.shape)
        elif i == K - 1:
            nxt = np.ones_like(t)
        else:
            feature = np.tanh((z - last_z) / H) if i else np.zeros_like(r)
            if policy == "phase":
                nxt = H * (i + 1 + .4*beta*feature)
            else:
                left = K-i-1
                step = (1-t)/(left+1) * (1 + .45*beta*feature)
                # Reserve between half and 1.5 nominal steps for every future call.
                nxt = np.clip(t + step, np.maximum(t+.5*H, 1-1.5*H*left),
                              np.minimum(t+1.5*H, 1-.5*H*left))
        if np.any(nxt <= t) or np.any(nxt > 1):
            raise ValueError("Non-increasing or out-of-range grid")
        times.append(nxt)
        offsets.append(query - t)
        # Keep only the velocity query affected by alpha, not the integration clock.
        r = r + (nxt - t)*v
        if not np.isfinite(r).all() or np.any(r <= 0):
            raise ValueError("Radial domain or finite check failed")
        t, last_z = nxt, z
    np.testing.assert_equal(t, np.ones_like(t))
    grid = np.stack(times)
    return r, grid, dict(nfe=len(times), mean_query_shift_abs=float(np.abs(offsets).mean()),
                         mean_grid_std=float(grid.std(axis=1).mean()),
                         min_step=float(np.diff(grid, axis=0, prepend=0).min()))


def radii(u):
    return np.sqrt(-2*np.log1p(-u)), 2 + SIGMA*ndtri(u)


def rmse(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))


def linear_grid(beta):
    u = np.arange(1, K+1)/K
    return u + .5*beta*u*(u-1)


def run(order, policy, seed0):
    start = time.monotonic()
    # Small deterministic calibration quadrature. Equal prior on each coefficient.
    r0, goal = radii((np.arange(64)+.5)/64)
    choices = np.array([-1., 0., 1.] if policy == "phase" else [-1., -.25, -.1, 0., .1, .25, 1.])
    zero = len(choices)//2
    losses = np.array([[rmse(rollout(r0, a, b, order, policy=policy)[0], goal)
                        for b in choices] for a in choices])
    # Separate marginal decisions on the two single-factor sweeps, frozen for joint use.
    temp = .1 * losses[zero, zero]
    pa, pb = softmax(-losses[:, zero]/temp), softmax(-losses[zero]/temp)
    a, b = float(pa @ choices), float(pb @ choices)
    params = dict(euler=(0, 0), calibration=(a, 0), policy=(0, b), joint=(a, b))
    fixed = {key: rollout(r0, *params[key], order, policy=policy)[1].mean(1)
             for key in ("policy", "joint")}
    params.update(static_policy=(0, 0), static_joint=(a, 0))
    params.update(shuffled_policy=(0, 0), shuffled_joint=(a, 0))
    # Equal search budgets: select both families on calibration data only.
    static_losses = np.array([[rmse(rollout(r0, u, 0, order, linear_grid(v),
                                            constant_query=True)[0], goal)
                               for v in choices] for u in choices])
    ai, bi = np.unravel_index(losses.argmin(), losses.shape)
    si, sj = np.unravel_index(static_losses.argmin(), static_losses.shape)
    params["best_dynamic"] = (choices[ai], choices[bi])
    params["best_static"] = (choices[si], 0)
    params["best_grid"] = (0, 0)
    params["fixed_query"] = (choices[static_losses[:, zero].argmin()], 0)
    params["fixed_query_dynamic_grid"] = (choices[si], choices[bi])
    params["dynamic_query_fixed_grid"] = (choices[ai], 0)
    fixed["best_static"] = linear_grid(choices[sj])
    fixed["dynamic_query_fixed_grid"] = fixed["best_static"]
    fixed["best_grid"] = linear_grid(choices[static_losses[zero].argmin()])
    # Independent stratified test nodes, paired across methods.
    u = np.concatenate([(np.arange(128)+np.random.default_rng(seed).random(128))/128
                        for seed in range(seed0, seed0+4)])
    perm = np.concatenate([128*j + np.random.default_rng(300+j).permutation(128) for j in range(4)])
    test, target = radii(u)
    results = {}
    for key, (alpha, beta) in params.items():
        replay = None
        if key.startswith("static_"):
            replay = fixed[key.removeprefix("static_")]
        elif key.startswith("shuffled_") or key in ("best_static", "best_grid", "dynamic_query_fixed_grid"):
            replay = fixed[key]
        constant = key in ("best_static", "fixed_query", "fixed_query_dynamic_grid")
        r, grid, diagnostics = rollout(test, alpha, beta, order, replay, policy, constant)
        if key in ("policy", "joint"):
            fixed["shuffled_"+key] = grid[:, perm]
        pairs = zip(r.reshape(4, -1), target.reshape(4, -1))
        results[key] = dict(**diagnostics, paired_rmse=rmse(r, target),
                            sorted_rmse=rmse(np.sort(r), np.sort(target)),
                            blocks=[rmse(x, y) for x, y in pairs],
                            mean=float(r.mean()), sd=float(r.std()))
    return dict(order=order, policy=policy, first_seed=seed0, k=K, n_cal=64, n_test=len(u), choices=choices.tolist(),
                static_losses=static_losses.tolist(), losses=losses.tolist(),
                temperature=float(temp), weights_a=pa.tolist(),
                weights_b=pb.tolist(), alpha=a, beta=b, results=results,
                elapsed_seconds=time.monotonic()-start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--policy", choices=["phase", "budget"], default="budget")
    p.add_argument("--first-seed", type=int, default=400)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    x = np.linspace(.01, 4, 50)
    np.testing.assert_allclose(velocity(x, np.zeros_like(x), 48), -x, atol=1e-12)
    for order in (48, 96):
        result = run(order, args.policy, args.first_seed)
        (args.output / f"ring-{order}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print(order, result["alpha"], result["beta"], result["elapsed_seconds"],
              {n: v["paired_rmse"] for n, v in result["results"].items()}, flush=True)


if __name__ == "__main__":
    main()
