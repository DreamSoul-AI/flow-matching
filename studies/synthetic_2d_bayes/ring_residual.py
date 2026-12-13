"""One predeclared CPU split for bounded residuals around the v4 Ring schedule."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ring_joint import H, K, linear_grid, radii, rmse, rollout, velocity

CAL = (610, 611)
TEST = tuple(range(710, 718))
SIZE = 128
ORDER = 96
GRID = linear_grid(-1)
WIDTH = np.diff(GRID, prepend=0.)
Q = (0., -.025, .025, -.05, .05, -.1, .1)
B = (0., -.05, .05, -.1, .1, -.2, .2)


def sample(seeds):
    return radii(np.concatenate([(np.arange(SIZE) + np.random.default_rng(s).random(SIZE))/SIZE
                                 for s in seeds]))


def simulate(x0, a=0., b=0., centers=None, replay=None):
    x, t, last = x0.copy(), np.zeros_like(x0), x0
    path = np.empty((K, 2, len(x0)))
    means = np.empty((K, 2))
    for i, end in enumerate(GRID):
        # The baseline clock and the current velocity query are separate.
        f = np.tanh(x - x0)
        mu = centers[i, 0] if centers is not None else 0.
        q = t + .0005 + a*H*(f-mu)/2 if replay is None else replay[i, 0]
        if np.any(q < 0) or np.any(q >= 1):
            raise ValueError("Invalid query")
        v = velocity(x, q, ORDER)
        z = x + (1-q)*v
        g = np.tanh((z-last)/H) if i else np.zeros_like(x)
        means[i] = f.mean(), g.mean()
        if replay is not None:
            nxt = replay[i, 1]
        elif i == K-1 or b == 0.:
            nxt = np.full_like(t, end)
        else:
            # Proposed next step redistributes only the remaining baseline widths.
            nu = centers[i, 1]
            proposed = (1-t)*WIDTH[i]/(1-(GRID[i-1] if i else 0.)) * (1+b*(g-nu)/2)
            lo = np.maximum(t + .75*WIDTH[i], 1-1.25*(1-end))
            hi = np.minimum(t + 1.25*WIDTH[i], 1-.75*(1-end))
            nxt = np.clip(t + proposed, lo, hi)
        h = nxt-t
        if np.any(h < .75*WIDTH[i]-1e-12) or np.any(h > 1.25*WIDTH[i]+1e-12):
            raise ValueError("Residual step outside budget")
        path[i] = q, nxt
        x = x + h*v
        last, t = z, nxt
    np.testing.assert_allclose(t, 1., atol=1e-13, rtol=0.)
    if not np.isfinite(path).all() or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("Invalid result")
    return x, path, means


def permutation():
    groups = []
    for j in range(len(TEST)):
        rng = np.random.default_rng(810+j)
        idx = rng.permutation(SIZE)
        while np.any(idx == np.arange(SIZE)):
            idx = rng.permutation(SIZE)
        groups.append(j*SIZE + idx)
    return np.concatenate(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    x, y = sample(CAL)
    base, _, centers = simulate(x)
    check = rollout(x, .25, 0., ORDER, GRID, constant_query=True)[0]
    np.testing.assert_array_equal(base, check)
    if set(TEST) & set(CAL) or K != 250:
        raise ValueError("Unexpected protocol")
    trials = {}
    for name, values in (("query", Q), ("next", B)):
        trials[name] = [rmse(simulate(x, v if name == "query" else 0.,
                                      v if name == "next" else 0., centers)[0], y)
                        for v in values]
    a = Q[int(np.argmin(trials["query"]))]
    b = B[int(np.argmin(trials["next"]))]
    arms = {"fixed": (0., 0.), "query": (a, 0.), "next": (0., b), "joint": (a, b)}
    avg = {key: simulate(x, *params, centers)[1].mean(2, keepdims=True)
           for key, params in arms.items() if key != "fixed"}
    # Seal all decisions before constructing held-out observations.
    lock = dict(cal=CAL, test=TEST, size=SIZE, order=ORDER, k=K, choices=[Q, B], trials=trials,
                arms=arms, centers=centers.tolist(), average_paths={k:v[:,:,0].tolist() for k,v in avg.items()},
                source_hash={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (Path(__file__), Path(__file__).with_name("ring_joint.py"))})
    (out/"locked.json").write_text(json.dumps(lock, allow_nan=False), encoding="utf8")
    split = time.perf_counter()
    x, y = sample(TEST)
    idx = permutation()
    samples = {}
    for key, params in arms.items():
        result, path, _ = simulate(x, *params, centers)
        samples[key] = result
        if key != "fixed":
            # Replay a paired q and integration clock, with no additional field calls per step.
            samples[key+"_shuffled"] = simulate(x, replay=path[:, :, idx])[0]
            samples[key+"_mean"] = simulate(x, replay=avg[key])[0]
    rows, summary = [], {}
    for name, values in samples.items():
        for j, seed in enumerate(TEST):
            s = slice(j*SIZE, (j+1)*SIZE)
            score = rmse(values[s], y[s])
            fixed = rmse(samples["fixed"][s], y[s])
            rows.append(dict(seed=seed, method=name, n=SIZE, nfe=K, rmse=score,
                             delta_vs_fixed=score-fixed, gain_pct=100*(1-score/fixed),
                             sorted_rmse=rmse(np.sort(values[s]), np.sort(y[s]))))
        score = rmse(values, y)
        summary[name] = dict(rmse=score, gain_pct=100*(1-score/rmse(samples["fixed"], y)),
                             sorted_rmse=rmse(np.sort(values), np.sort(y)))
    with (out/"paired.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    end = time.perf_counter()
    report = dict(a=a, b=b, calibration_seconds=split-start, evaluation_seconds=end-split,
                  total_seconds=end-start, results=summary)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
