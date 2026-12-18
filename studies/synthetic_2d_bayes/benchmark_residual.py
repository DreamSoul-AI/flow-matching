"""Matched CPU benchmark of query and next-clock residuals on six fields."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmark_fields import FIELDS, RADIAL, field_for, inputs, reference
from ring_residual import GRID, H, K, WIDTH, simulate

LOCK = Path(__file__).resolve().parents[2] / "docs/记录 Records/运行记录 Run Record/2026-12-13 Ring 留出残差/locked.json"
CAL = (1200, 1201)
TEST = tuple(range(1300, 1308))
SIZE = 128
ARMS = {"fixed": (0., 0.), "query": (-.1, 0.), "next": (0., .2), "joint": (-.1, .2)}


def radius(x):
    return np.sqrt(np.sum(x*x, axis=1))


def rmse(x, y):
    return float(np.sqrt(np.mean(np.sum((x-y)**2, axis=1))))


def integrate(field, x0, a=0., b=0., means=None, replay=None, initial=False, uniform=False):
    x = last = x0
    r0 = radius(x0)
    t = np.zeros(len(x))
    path = np.empty((K, 2, len(x)))
    stats = np.empty((K, 3))
    for i, end in enumerate(GRID):
        # A: current state determines the time label passed to the velocity field.
        f = np.tanh(radius(x)-r0)
        prior = GRID[i-1] if i else 0.
        f0 = prior*np.tanh(np.sqrt(2*np.log(2))-r0)
        residual = 0. if means is None else (f0-means[i, 2] if initial else f-means[i, 0])/2
        q = t+.0005 + a*H*residual
        if uniform:
            q = t
        if replay is not None:
            q = replay[i, 0]
        if np.any((q < 0) | (q >= 1)):
            raise ValueError("Invalid field time")
        v = field(x, q)
        # B: predicted endpoint change determines the next integration time.
        z = x + (1-q[:, None])*v
        g = np.tanh((radius(z)-radius(last))/H) if i else np.zeros_like(t)
        stats[i] = f.mean(), g.mean(), f0.mean()
        if replay is not None:
            nxt = replay[i, 1]
        elif uniform:
            nxt = np.full_like(t, (i+1)/K)
        elif i == K-1 or b == 0.:
            nxt = np.full_like(t, end)
        else:
            proposed = (1-t)*WIDTH[i]/(1-prior)*(1+b*(g-means[i, 1])/2)
            lo = np.maximum(t+.75*WIDTH[i], 1-1.25*(1-end))
            hi = np.minimum(t+1.25*WIDTH[i], 1-.75*(1-end))
            nxt = np.clip(t+proposed, lo, hi)
        h = nxt-t
        if np.any(h <= 0) or (not uniform and np.any(abs(h-WIDTH[i]) > .25*WIDTH[i]+1e-12)):
            raise ValueError("Invalid integration grid")
        path[i] = q, nxt
        x = x + h[:, None]*v
        t, last = nxt, z
    np.testing.assert_allclose(t, 1., atol=1e-12, rtol=0.)
    if not np.isfinite(x).all() or not np.isfinite(path).all():
        raise ValueError("Nonfinite result")
    return x, path, stats


def lookup(r, path, new_r):
    # Only schedules from calibration samples, never reference endpoints.
    idx = r.argsort()
    return np.stack([np.interp(new_r, r[idx], row[idx]) for row in path.reshape(-1, len(r))]).reshape(K, 2, -1)


def permutation():
    groups = []
    for i in range(len(TEST)):
        rng = np.random.default_rng(1400+i)
        p = rng.permutation(SIZE)
        while np.any(p == np.arange(SIZE)):
            p = rng.permutation(SIZE)
        groups.append(p+i*SIZE)
    return np.concatenate(groups)


def bench(name, lock):
    start = time.perf_counter()
    field = field_for(name)
    cal = inputs(name, CAL, SIZE)
    _, _, means = integrate(field, cal)
    if name == "ring":
        means[:, :2] = lock["centers"]
    # Only the initial-radius arm selects a coefficient on this calibration split.
    target, cal_gap = reference(name, cal)
    candidates = lock["choices"][0]
    errors = [rmse(integrate(field, cal, a=a, means=means, initial=True)[0], target)
              for a in candidates]
    a0 = candidates[int(np.argmin(errors))]
    bank = {}
    for key in ("query", "joint"):
        y, bank[key], _ = integrate(field, cal, *ARMS[key], means)
        if name == "ring":
            old = simulate(cal[:, 0], *ARMS[key], means[:, :2])[0]
            np.testing.assert_allclose(y[:, 0], old, rtol=0., atol=1e-10)
    split = time.perf_counter()
    x = inputs(name, TEST, SIZE)
    perm = permutation()
    out = {}
    out["uniform"] = integrate(field, x, uniform=True)[0]
    for key, params in ARMS.items():
        out[key], paths, _ = integrate(field, x, *params, means)
        if key == "joint":
            out["shuffled"] = integrate(field, x, replay=paths[:, :, perm])[0]
    out["initial"] = integrate(field, x, a=a0, means=means, initial=True)[0]
    for key, paths in bank.items():
        table = lookup(radius(cal), paths, radius(x))
        out["lookup_"+key] = integrate(field, x, replay=table)[0]
    # Diagnostic added after the first six-field run. No tuning on held-out rows.
    if name not in RADIAL:
        dist, idx = cKDTree(cal).query(x, k=4)
        weights = 1 / np.maximum(dist, 1e-12)**2
        weights /= weights.sum(axis=1, keepdims=True)
        replay = np.einsum("ij,tkij->tki", weights, bank["joint"][:, :, idx])
        out["lookup_xy"] = integrate(field, x, replay=replay)[0]
    target, gap = reference(name, x)
    rows = []
    for j, seed in enumerate((*TEST, "all")):
        s = slice(j*SIZE, (j+1)*SIZE) if seed != "all" else slice(None)
        fixed = rmse(out["fixed"][s], target[s])
        joint = rmse(out["joint"][s], target[s])
        for key, value in out.items():
            score = rmse(value[s], target[s])
            distances = radius(value[s]-target[s])
            trimmed = np.sort(distances)[:int(.99*len(distances))]
            rows.append(dict(field=name, seed=seed, method=key, n=len(value[s]), nfe=K,
                             rmse=score, delta_vs_fixed=score-fixed,
                             median_error=float(np.median(distances)), max_error=float(distances.max()),
                             trimmed_rmse=float(np.sqrt(np.mean(trimmed**2))),
                             gain_pct=100*(1-score/fixed),
                             recovered_joint_pct=100*(fixed-score)/(fixed-joint) if joint<fixed else None))
    info = dict(initial_a=a0, calibration_rmse=errors, calibration_gap=cal_gap, reference_gap=gap,
                calibration_s=split-start, test_and_reference_s=time.perf_counter()-split)
    return rows, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    if any(tuple(lock["arms"][m]) != v for m, v in ARMS.items()) or set(TEST)&set(CAL+tuple(lock["test"])):
        raise ValueError("Residual lock or seed mismatch")
    start = time.perf_counter()
    report = dict(cal=CAL, test=TEST, size=SIZE, arms=ARMS, candidates=lock["choices"][0],
                  hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (LOCK, Path(__file__), Path(__file__).with_name("benchmark_fields.py"),
                           Path(__file__).with_name("ring_residual.py"), Path(__file__).with_name("ring_joint.py"))},
                  fields={})
    for name in FIELDS:
        rows, info = bench(name, lock)
        with (out/(name+".csv")).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        report["fields"][name] = info
        print(name, info, {r["method"]:round(r["gain_pct"], 2) for r in rows if r["seed"] == "all"}, flush=True)
    report["seconds"] = time.perf_counter()-start
    (out/"protocol.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
