"""Read-only trajectory analysis. No model imports, inference, or fitted parameters."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def decompose(delta, k):
    # For an Euler step and a nondegenerate previous chord, the projection
    # error in that same coordinate contracts by (1 - h/(1-t_prev)).
    diff = np.diff(delta, axis=0)
    fixed = -delta[:-1] / np.arange(k, 1, -1)[:, None]
    return diff, fixed, diff - fixed


def corr(x, y):
    a, b = x - x.mean(), y - y.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den else None


def ranks(x):
    return (x[:, None] > x).sum(1) + 0.5 * (x[:, None] == x).sum(1)


def verify_algebra():
    # Two exact algebraic fixtures: constant velocity and a turning chord.
    x = np.array([.1, .2])
    v = np.array([.7, -.1])
    d = x + .75 * v
    next_x = x + .25 * v
    for new_d in (d, np.array([.4, .5])):
        a = x @ d / (d @ d) - .25
        b = next_x @ new_d / (new_d @ new_d) - .5
        diff, fixed, drift = decompose(np.array([[0], [a], [b], [0]]), 4)
        direct = next_x @ new_d / (new_d @ new_d) - next_x @ d / (d @ d)
        np.testing.assert_allclose([diff[1, 0], fixed[1, 0], drift[1, 0]],
                                   [b-a, -a/3, direct], atol=1e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    p = args.run
    verify_algebra()
    paths = [p / name for name in ("complete.json", "euler_trace.npy", "euler_local.npy",
                                    "precision.jsonl")]
    meta = json.loads(paths[0].read_text(encoding="utf8"))
    trace, local = [np.load(f, allow_pickle=False).astype(float) for f in paths[1:3]]
    records = [json.loads(line) for line in paths[3].read_text(encoding="utf8").splitlines()]
    keys = ("delta", "correction", "optimal", "euler_sq", "corrected_sq", "gap_sq")
    fp = np.array([[r[key] for key in keys] for r in records], dtype=float).transpose(0, 2, 1)
    probes = meta["probes"]
    k = meta["k"]
    if (k != 250 or meta["seed"] != 20261213 or meta["n"] != 32 or len(meta["labels"]) != 32
            or probes != [0, 25, 62, 125, 187, 225, 248] or [r["step"] for r in records] != probes
            or meta["trace"] != ["tau_minus_t", "step_adjustment"]
            or meta["local"] != ["tau_minus_t", "step_adjustment", "optimal_adjustment",
                                 "euler_sq", "geometry_sq", "midpoint_gap_sq"]
            or trace.shape != (250, 32, 2) or local.shape != (7, 32, 6) or fp.shape != (7, 8, 6)
            or not all(np.isfinite(a).all() for a in (trace, local, fp))
            or np.any(trace[:, :, 1]) or not np.array_equal(trace[probes, :, 0], local[:, :, 0])):
        raise ValueError("Input mismatch: expected aligned sit250-v1 Euler data")
    diff, fixed, drift = decompose(trace[:, :, 0], k)
    aligned, summary, steps = [], [], []
    for precision, block in (("bf16", local), ("fp32", fp)):
        for step, batch in zip(probes, block):
            delta, change, target, e, g, gap = batch.T
            np.testing.assert_allclose(change, np.clip(-delta, -.002, .002), atol=2e-10)
            # Recover speed from two saved errors. Not identifiable at change=0.
            denom = change * (change - 2 * target)
            speed2 = np.divide(g-e, denom, out=np.full_like(e, np.nan), where=denom != 0)
            if step and (not np.isfinite(speed2).all() or np.min(speed2) <= 0):
                raise ValueError("Cannot recover squared velocity")
            bound = np.sqrt(gap / speed2)
            stage = "start" if not step else "early" if step < 100 else "middle" if step < 180 else "late"
            base = dict(precision=precision, stage=stage, step=step, t=step/k)
            signals = dict(delta=delta, diff=None, fixed=None, chord_update=None)
            if step and precision == "bf16":
                signals.update(diff=diff[step-1], fixed=fixed[step-1], chord_update=drift[step-1])
            for j, value in enumerate(target):
                aligned.append(dict(**base, row=j, label=meta["labels"][j], optimal=value,
                                    applied=change[j], euler_sq=e[j], gap_sq=gap[j],
                                    refinement_bound=bound[j] if step else None,
                                    **{key: x[j] if x is not None else None for key, x in signals.items()}))
            steps.append(dict(**base, n=len(target), mean_opt=target.mean(),
                              abs_opt=abs(target).mean(), abs_delta=abs(delta).mean(),
                              negative=int(sum(target < 0)), gap_ratio=gap.sum()/e.sum(),
                              sign_certified=int(sum(abs(target) > bound)) if step else None))
            if not step:
                continue
            for key, x in signals.items():
                if x is None:
                    continue
                # Positive r means that negative feedback tracks the signed correction.
                idx = np.arange(len(x))
                loo = [corr(-x[idx != j], target[idx != j]) for j in idx]
                summary.append(dict(**base, signal=key, n=len(x), abs_signal=abs(x).mean(),
                                    abs_opt=abs(target).mean(), sign_hits=int(sum(x*target < 0)),
                                    always_shorten=int(sum(target < 0)), r=corr(-x, target),
                                    rank_r=corr(ranks(-x), ranks(target)),
                                    loo_min=min(loo), loo_max=max(loo)))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "aligned.csv", aligned)
    save(args.output / "signals.csv", summary)
    save(args.output / "steps.csv", steps)
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    (args.output / "inputs.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")
    print(len(aligned), "rows,", len(summary), "within-step comparisons")


if __name__ == "__main__":
    main()
