"""Calibrate early time decisions independently at each MNIST call budget."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from calibrate_euler_grid import SHIFTS, grid
from evaluate import sample
from time_branches import advance, images, interval, kernel, load_models, predict, rollout_tail, save, score, torch


BUDGETS = (4, 8, 16, 32, 64)
ANCHOR = .25
OFFSETS = (-.1, -.05, 0., .05, .1)
MULTIPLIERS = (-.5, .5, 1., 1.5, 1.75)


def intervention(model, initial, budget, offset, multiplier, calls):
    prefix = max(2, budget // 4)
    state = initial
    for step in range(prefix):
        current = ANCHOR * step / prefix
        endpoint = predict(model, state, current)
        state = advance(state, endpoint, current, ANCHOR * (step+1) / prefix)
    endpoint = predict(model, state, ANCHOR + offset)
    first_calls = len(calls)
    assert first_calls == prefix + 1
    remaining = budget - first_calls
    fraction = multiplier / (remaining + 1)
    output = rollout_tail(model, state, endpoint, ANCHOR, remaining, fraction, calls)
    return output, first_calls + len(calls)


def batches(reference, heldout, four_call):
    previous = torch.randperm(len(reference), generator=torch.Generator().manual_seed(147000))
    old_grid = torch.randperm(len(reference), generator=torch.Generator().manual_seed(144000))
    excluded = set(previous[:3072].tolist()) | set(old_grid[8192:9728].tolist())
    former = json.loads((heldout / "protocol.json").read_text())
    excluded.update(i for batch in former["batches"] for i in batch["images"])
    excluded.update(json.loads((four_call / "protocol.json").read_text())["indices"])
    permutation = torch.randperm(len(reference), generator=torch.Generator().manual_seed(151000)).tolist()
    selected = [i for i in permutation if i not in excluded][:16 * 96]
    assert len(selected) == len(set(selected)) == 16*96
    return [dict(seed=151100+i, indices=selected[96*i:96*(i+1)]) for i in range(16)]


def summarize(rows):
    result = []
    for budget in BUDGETS:
        same_budget = [r for r in rows if r["nfe"] == budget]
        for metric in ("clip", "raw"):
            def values(arm):
                group = sorted((r for r in same_budget if r["arm"] == arm), key=lambda r:(r["model"],r["seed"]))
                return np.array([r[metric] for r in group]).reshape(3,12)
            joint = values("joint")
            for arm in sorted({r["arm"] for r in same_budget}):
                observed = values(arm)
                result.append(dict(nfe=budget, metric=metric, arm=arm, mean=observed.mean(),
                                   **interval(joint-observed)))
    return result


@torch.inference_mode()
def run(weights, prior, heldout, four_call, out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    data, digest = images("t10k")
    groups = batches(data, heldout, four_call)
    models = list(load_models(weights, prior))
    out.mkdir(parents=True, exist_ok=False)
    (out / "split.json").write_text(json.dumps(dict(data_sha256=digest, batches=groups, calibration_count=4), indent=2))

    def evaluate(model, calls, initial, target, yy, seed, budget, arm, a, b):
        calls.clear()
        if arm in ("uniform_euler", "calibrated_euler", "ab2"):
            output = sample(model, initial, grid(budget,a), "ab2" if arm=="ab2" else "euler", seed)
            nfe = len(calls)
        else:
            output, nfe = intervention(model,initial,budget,a,b,calls)
        assert nfe == budget
        return dict(arm=arm, a=a, b=b, nfe=nfe, **score(output,target,yy))

    for stage, split in (("calibration",groups[:4]), ("test",groups[4:])):
        rows = []
        if stage == "test":
            (out / "choices.json").write_text(json.dumps(choices,indent=2))
        for model_seed, model, calls in models:
            for batch in split:
                seed = batch["seed"]
                target = data[batch["indices"]]
                initial = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
                yy = kernel(target, target)
                for budget in BUDGETS:
                    if stage == "calibration":
                        settings = [("calibrated_euler", a, 1.) for a in SHIFTS]
                        settings += [("candidate", a, b) for a,b in product(OFFSETS,MULTIPLIERS)]
                    else:
                        settings = [("uniform_euler",1.,1.),("ab2",1.,1.),("matched_euler",0.,1.), *choices[budget]]
                    for arm,a,b in settings:
                        result = evaluate(model,calls,initial,target,yy,seed,budget,arm,a,b)
                        rows.append(dict(model=model_seed,seed=seed,**result))
            print(stage,model_seed,round(time.perf_counter()-start,1),flush=True)
        if stage == "calibration":
            choices = {}
            for budget in BUDGETS:
                matched = [r for r in rows if r["nfe"] == budget]
                def choose(arm, candidates, source):
                    def loss(pair):
                        a,b = pair
                        scores = [r["clip"] for r in matched if (r["arm"],r["a"],r["b"]) == (source,a,b)]
                        assert len(scores) == 12
                        return np.mean(scores)
                    a,b = min(candidates,key=loss)
                    return (arm,a,b)
                choices[budget] = [
                    choose("calibrated_euler", [(a,1.) for a in SHIFTS], "calibrated_euler"),
                    choose("inference_only", [(a,1.) for a in OFFSETS], "candidate"),
                    choose("acquisition_only", [(0.,b) for b in MULTIPLIERS], "candidate"),
                    choose("joint", list(product(OFFSETS,MULTIPLIERS)), "candidate"),
                ]
        save(out / f"{stage}.csv", rows)
    save(out / "summary.csv", summarize(rows))
    (out / "meta.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,
                                                   torch=str(torch.__version__),threads=2),indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("weights","prior","heldout","four_call","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.weights,args.prior,args.heldout,args.four_call,args.out)
