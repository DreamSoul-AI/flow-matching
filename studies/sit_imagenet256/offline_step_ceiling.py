"""FP32 one-step error budgets from existing precision.jsonl, without inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from offline_progress import save


def ceiling(c, best, e, g):
    denom = c * (c - 2 * best)
    if np.any(denom == 0):
        raise ValueError("Cannot recover speed at a degenerate observation")
    w = (g - e) / denom
    if not (np.isfinite(w).all() and np.all(w > 0) and np.all(e >= w * best**2)):
        raise ValueError("Inconsistent projection or nonpositive squared speed")
    shared = (w * best).sum(1) / w.sum(1)
    gain = w * best**2
    common = w.sum(1) * shared**2
    np.testing.assert_allclose(gain.sum(1) - common,
                               (w * (best - shared[:, None])**2).sum(1), atol=1e-16)
    return gain, common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    table = args.tables
    source = (args.run / "precision.jsonl").read_bytes()
    hashes = json.loads((table / "inputs.json").read_text(encoding="utf8"))
    if hashlib.sha256(source).hexdigest() != hashes["precision.jsonl"]:
        raise ValueError("Precision run does not match the trajectory tables")
    data = [json.loads(line) for line in source.splitlines()]
    if [r["step"] for r in data] != [0, 25, 62, 125, 187, 225, 248]:
        raise ValueError("Unexpected probe steps")
    steps = [r["step"] for r in data[1:]]
    c, best, e, g = (np.array([r[key] for r in data[1:]]) for key in
                     ("correction", "optimal", "euler_sq", "corrected_sq"))
    if e.shape != (6, 8):
        raise ValueError("Expected eight trajectories")
    gain, common = ceiling(c, best, e, g)

    def summarize(name, mask):
        base = e[mask].sum()
        indiv = gain[mask].sum()
        pooled = common[mask].sum()
        ratios = [(indiv - gain[mask, j].sum()) / (base - e[mask, j].sum())
                  for j in range(8)]
        return dict(step=name, n=e[mask].size, euler_sq_sum=base,
                    mean_abs_optimal_h_fraction=np.abs(best[mask]).mean() * 250,
                    common_pct=100*pooled/base, individual_pct=100*indiv/base,
                    extra_pct_points=100*(indiv-pooled)/base,
                    individual_loo_min_pct=100*min(ratios), individual_loo_max_pct=100*max(ratios))

    rows = [summarize(s, [i]) for i, s in enumerate(steps)]
    rows += [summarize("all", slice(None)), summarize("without_248", slice(None, -1))]
    save(table / "ceiling.csv", rows)
    print(rows[-2])


if __name__ == "__main__":
    main()
