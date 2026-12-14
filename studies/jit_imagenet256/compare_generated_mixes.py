"""Swap the current state and scored image independently on frozen JiT traces."""

import argparse
import json
from pathlib import Path

import torch
import numpy as np

from compare_time_conditions import conditions
from train_endpoint_time import PredictTime, SEEDS, dump


QUERIES = (0, .25, .5, .75, .96875)
MIXES = (.50, .75, .95)


def load_models(path):
    for seed in SEEDS:
        weights = torch.load(path / f"full-{seed}.pt", weights_only=True, map_location="cpu")
        model = PredictTime(weights["center"], weights["scale"], residual=False)
        model.load_state_dict(weights)
        yield seed, model.eval()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    meta = json.loads((args.preview / "meta.json").read_text(encoding="utf8"))
    noise = torch.from_numpy(np.load(args.preview / "initial.npy"))
    models = list(load_models(args.clocks))
    rows = []
    with np.load(args.states) as cache:
        np.testing.assert_array_equal(cache["initial"], noise.numpy())
        np.testing.assert_array_equal(cache["current_t"], meta["queries"])
        for cfg in (1, 3):
            endpoints = np.load(args.preview / f"endpoint_cfg{cfg}.npy", mmap_mode="r")
            states = cache[f"cfg{cfg}"]
            anchor = torch.from_numpy(endpoints[-1].copy())
            observations = [(f"mix_{s:g}", torch.lerp(noise, anchor, s)) for s in MIXES]
            for q in QUERIES:
                index = meta["queries"].index(q)
                actual = torch.from_numpy(states[index])
                straight = torch.lerp(noise, anchor, q)
                query = torch.full((len(noise),), q)
                generated = torch.from_numpy(endpoints[index].copy())
                for name, observed in [("generated", generated), *observations]:
                    real_features = conditions(noise, query, actual, observed)
                    straight_features = conditions(noise, query, straight, observed)
                    for seed, model in models:
                        a = model(real_features).clamp(0, 1).numpy()
                        b = model(straight_features).clamp(0, 1).numpy()
                        rows.extend(dict(cfg=cfg, query=q, clock=seed, class_id=label[0], observed=name,
                                         actual_state=float(u), interpolated_state=float(v),
                                         state_delta=float(v - u))
                                    for label, u, v in zip(meta["classes"], a, b))
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "mix_swap_scores.csv", rows)
    protocol = dict(preview=str(args.preview), state_cache=str(args.states), clock_weights=str(args.clocks),
                    queries=QUERIES, mixes=MIXES, generated_anchor="last JiT endpoint prediction before Euler update",
                    weight_sha256=meta["weight_sha256"], device="CPU", threads=torch.get_num_threads())
    (args.out / "mix_swap_meta.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--clocks", type=Path, required=True)
    run(parser.parse_args())
