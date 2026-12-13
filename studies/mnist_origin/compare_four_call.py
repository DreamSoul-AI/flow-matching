"""Compare locked four-call policies and AB2 on shared, disjoint batches."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from calibrate_euler_grid import grid
from evaluate import sample
from time_branches import advance, images, interval, kernel, load_models, predict, rollout_tail, save, score, torch


@torch.inference_mode()
def run(weights, prior, grid_study, branch_study, out):
    torch.set_num_threads(2)
    reference, digest = images("t10k")
    frozen = json.loads((branch_study / "protocol.json").read_text())
    assert frozen["data_sha256"] == digest
    prior_grid_indices = torch.randperm(len(reference), generator=torch.Generator().manual_seed(144000))
    prior_branch_indices = torch.randperm(len(reference), generator=torch.Generator().manual_seed(147000))
    excluded = set(prior_grid_indices[8192:9728].tolist()) | set(prior_branch_indices[:3072].tolist())
    excluded.update(i for batch in frozen["batches"] for i in batch["images"])
    shuffled = torch.randperm(len(reference), generator=torch.Generator().manual_seed(149000)).tolist()
    selected = [i for i in shuffled if i not in excluded][:12 * 96]
    assert len(selected) == len(set(selected)) == 12 * 96
    with (grid_study / "summary.csv").open() as stream:
        row, = [r for r in csv.DictReader(stream) if r["budget"] == "4" and r["scale"] == "raw"]
    shift = float(row["chosen_shift"])
    policy, = [r for r in frozen["policies"] if (r["time"], r["budget"], r["arm"]) == (.25, 1, "both")]
    methods = ("uniform_euler", "calibrated_euler", "joint", "uniform_ab2")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "protocol.json").open("x") as stream:
        json.dump(dict(data_sha256=digest, shuffle_seed=149000, indices=selected,
                       noise_seeds=list(range(149100,149112)), shift=shift, joint=policy), stream, indent=2)
    rows = []
    for model_seed, model, calls in load_models(weights, prior):
        for i, seed in enumerate(range(149100, 149112)):
            target = reference[selected[96*i:96*(i+1)]]
            initial = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
            yy = kernel(target, target)
            for method in methods:
                calls.clear()
                if method == "joint":
                    endpoint = predict(model, initial, 0.)
                    state = advance(initial, endpoint, 0., .125)
                    endpoint = predict(model, state, .125)
                    state = advance(state, endpoint, .125, .25)
                    endpoint = predict(model, state, policy["query"])
                    prefix_calls = len(calls)
                    output = rollout_tail(model, state, endpoint, .25, 1, policy["fraction"], calls)
                    nfe = prefix_calls + len(calls)
                else:
                    schedule = grid(4, shift if method == "calibrated_euler" else 1.)
                    output = sample(model, initial, schedule, "ab2" if method == "uniform_ab2" else "euler", seed)
                    nfe = len(calls)
                assert nfe == 4
                rows.append(dict(model=model_seed, seed=seed, method=method, nfe=nfe, **score(output, target, yy)))
    summary = []
    for metric in ("clip", "raw"):
        def values(method):
            return np.array([r[metric] for r in rows if r["method"] == method]).reshape(3, 12)
        joint = values("joint")
        for method in methods:
            baseline = values(method)
            summary.append(dict(metric=metric, method=method, mean=baseline.mean(),
                                **interval(joint-baseline)))
    save(out / "paired.csv", rows)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
