"""Freeze and replay selected MNIST time interventions on disjoint batches."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from time_branches import advance, images, interval, kernel, load_models, predict, rollout_tail, save, score, torch


ARMS = ("neither", "inference_only", "acquisition_only", "both")
TIMES = (.25, .5)
BUDGETS = (1, 3)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(prior, source, out):
    data, data_sha = images("t10k")
    assert data_sha == json.loads((prior / "eval.json").read_text())["test_sha256"]
    original = source / "acquisition_test.csv"
    choices = {}
    with original.open() as stream:
        for row in csv.DictReader(stream):
            key = (float(row["time"]), int(row["budget"]), row["arm"])
            if key[0] not in TIMES or key[2] not in ARMS:
                continue
            choice = {name: float(row[name]) for name in ("query", "fraction", "next_t")}
            assert choices.setdefault(key, choice) == choice
    assert len(choices) == len(TIMES) * len(BUDGETS) * len(ARMS)
    prior_indices = set(torch.randperm(len(data), generator=torch.Generator().manual_seed(147000))[:3072].tolist())
    shuffle = torch.randperm(len(data), generator=torch.Generator().manual_seed(148090)).tolist()
    eligible = [i for i in shuffle if i not in prior_indices]
    batches = [dict(seed=148110+i, images=eligible[96*i:96*(i+1)]) for i in range(12)]
    assert len(set(i for b in batches for i in b["images"])) == 12*96
    policies = [dict(time=t, budget=b, arm=a, **choice) for (t, b, a), choice in sorted(choices.items())]
    meta = dict(data_sha256=data_sha, source_policy_sha256=digest(original), image_shuffle_seed=148090,
                source_excluded_images=len(prior_indices), batches=batches, policies=policies)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "protocol.json").open("x") as stream:
        json.dump(meta, stream, indent=2)


def summarize(rows):
    summary = []
    models = sorted({row["model"] for row in rows})
    for anchor in TIMES:
        for budget in BUDGETS:
            subset = [r for r in rows if (r["time"],r["budget"]) == (anchor,budget)]
            for metric in ("raw", "clip"):
                def values(arm):
                    r = sorted((r for r in subset if r["arm"] == arm), key=lambda r: (r["model"], r["seed"]))
                    return np.array([r[metric] for r in r]).reshape(len(models), -1)
                base = values("neither")
                for arm in ARMS:
                    observed = values(arm)
                    for label, block in [*zip(models, ((i,) for i in range(len(models)))), ("mean", tuple(range(len(models))))]:
                        index = list(block)
                        summary.append(dict(time=anchor, budget=budget, metric=metric, arm=arm, model=label,
                                            baseline=base[index].mean(), value=observed[index].mean(),
                                            **interval(observed[index]-base[index])))
    return summary


@torch.inference_mode()
def evaluate(weights, prior, out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    protocol = out / "protocol.json"
    config = json.loads(protocol.read_text())
    data, data_sha = images("t10k")
    assert config["data_sha256"] == data_sha
    rows = []
    for model_seed, model, calls in load_models(weights, prior):
        for batch in config["batches"]:
            seed = batch["seed"]
            reference = data[batch["images"]]
            initial = torch.randn(reference.shape, generator=torch.Generator().manual_seed(seed))
            yy = kernel(reference, reference)
            for row in config["policies"]:
                anchor, remaining, query = row["time"], row["budget"], row["query"]
                prefix_length = int(8*anchor)
                calls.clear()
                state = initial
                for j in range(prefix_length):
                    current = j/8
                    state = advance(state, predict(model, state, current), current, (j+1)/8)
                endpoint = predict(model, state, query)
                prefix_calls = calls.copy()
                assert len(prefix_calls) == prefix_length+1
                assert np.allclose(prefix_calls, [*(j/8 for j in range(prefix_length)), query])
                output = rollout_tail(model,state,endpoint,anchor,remaining,row["fraction"],calls)
                nfe = len(prefix_calls) + len(calls)
                assert nfe == prefix_length+1+remaining
                assert torch.isfinite(output).all()
                rows.append(dict(**row, model=model_seed, seed=seed, nfe=nfe, **score(output,reference,yy)))
    save(out / "paired.csv", rows)
    save(out / "summary.csv", summarize(rows))
    with (out / "meta.json").open("x") as stream:
        json.dump(dict(seconds=time.perf_counter()-start, torch=str(torch.__version__), threads=2,
                       protocol_sha256=digest(protocol)), stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prior,args.source,args.out)
    else:
        evaluate(args.weights,args.prior,args.out)
