"""Compare current-state inputs on labelled mixes and frozen JiT traces."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d
import numpy as np
from scipy.stats import spearmanr

from read_endpoint_times import features, known_pairs, plot
from train_endpoint_time import dump, train, test, FIT, VALID, TEST, IMAGE_START, NOISE_SEED, SEEDS


QUERY_SEED = 169330
FIXED = (.25, .5, .75)
HORIZONS = (4, 6)
ARMS = {"query_only": [5], "prior": list(range(5)), "add_query": list(range(6)),
        "full": list(range(12))}


def conditions(noise, query, current, observed):
    observed_features = features(observed, noise)
    current_features = features(current, noise)
    similarity = (observed * current).mean((1, 2, 3))
    return torch.column_stack((observed_features, query, current_features, similarity))


def known_conditions(path):
    rng = torch.Generator().manual_seed(QUERY_SEED)
    mixed, fixed, labels = [], {q: [] for q in FIXED}, []
    for index, (clean, noise, target) in enumerate(known_pairs(path, IMAGE_START, FIT + VALID + TEST, NOISE_SEED)):
        query = torch.rand(len(clean), generator=rng) * (31 / 32)
        query[::8] = 0
        observed = torch.lerp(noise, clean, target[:, None, None, None])
        current = torch.lerp(noise, clean, query[:, None, None, None])
        mixed.append(conditions(noise, query, current, observed))
        labels.append(target)
        if index * 16 >= FIT + VALID:
            for q in FIXED:
                fixed[q].append(conditions(noise, torch.full_like(query, q), torch.lerp(noise, clean, q), observed))
    return torch.cat(mixed), {q: torch.cat(values) for q, values in fixed.items()}, torch.cat(labels)


def replay_states(outputs, noise, query_times, floor, final_image):
    state = noise.clone()
    states = []
    for value, t, next_t in zip(outputs, query_times, (*query_times[1:], 1.0)):
        states.append(state.numpy())
        state = state + (torch.from_numpy(value.copy()) - state) * ((next_t - t) / max(1 - t, floor))
    pixels = state.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).permute(0, 2, 3, 1)
    np.testing.assert_array_equal(pixels.numpy(), final_image)
    return np.stack(states)


@torch.inference_mode()
def examine(args, models):
    manifest = json.loads((args.preview / "meta.json").read_text(encoding="utf8"))
    noise = torch.from_numpy(np.load(args.preview / "initial.npy"))
    rows, rank, charts = [], [], {}
    with (np.load(args.states) if args.states else nullcontext()) as state_cache:
        if state_cache is not None:
            np.testing.assert_array_equal(state_cache["initial"], noise.numpy())
            np.testing.assert_array_equal(state_cache["current_t"], manifest["queries"])
        for cfg in (1, 3):
            outputs = np.load(args.preview / f"endpoint_cfg{cfg}.npy", mmap_mode="r")
            if state_cache is not None:
                states = state_cache[f"cfg{cfg}"]
            else:
                states = replay_states(outputs, noise, manifest["queries"], manifest["time_denominator_floor"],
                                       np.load(args.preview / f"final_cfg{cfg}.npy"))
            np.testing.assert_array_equal(states[0], noise.numpy())
            x = torch.stack([conditions(noise, torch.full((len(noise),), q), torch.from_numpy(state),
                                        torch.from_numpy(output.copy()))
                             for q, state, output in zip(manifest["queries"], states, outputs)])
            pooled = torch.stack([avg_pool2d(torch.from_numpy(output.copy()), 4)
                                  for output in outputs])
            for method, seed, model in models:
                score = model(x[:, :, ARMS[method]].flatten(0, 1)).clamp(0, 1).view(x.shape[:2])
                if method == "full" and seed == SEEDS[0]:
                    charts[cfg] = score.numpy()
                for i, readings in enumerate(score):
                    rows.extend(dict(method=method, seed=seed, cfg=cfg, call=i + 1, query=manifest["queries"][i],
                                     class_id=label[0], tprime=float(value))
                                for label, value in zip(manifest["classes"], readings))
                for q in FIXED:
                    i = manifest["queries"].index(q)
                    for horizon in HORIZONS:
                        later = i + horizon
                        future_change = (pooled[later] - pooled[i]).abs().mean((1, 2, 3)).numpy()
                        values = score[i].numpy()
                        rho = float(spearmanr(values, future_change).statistic) if np.ptp(values) else None
                        rank.append(dict(method=method, seed=seed, cfg=cfg, query=q, later_call=later + 1,
                                         horizon=later - i, n=len(values), range=float(np.ptp(values)),
                                         rho=rho))
    return rows, rank, charts, manifest


def run(args):
    torch.set_num_threads(2)
    x, fixed, targets = known_conditions(args.reference)
    test_targets = targets[-TEST:]
    args.out.mkdir(parents=True, exist_ok=False)
    models, results = [], []
    for name, columns in ARMS.items():
        for seed in SEEDS:
            model, val, step = train(x[:, columns], targets, seed, residual=False)
            torch.save(model.state_dict(), args.out / f"{name}-{seed}.pt")
            models.append((name, seed, model))
            subsets = {"mixed": x[-TEST:], **fixed}
            for query, values in subsets.items():
                results.append(dict(arm=name, seed=seed, query=query, step=step, validation_mae=val,
                                    **test(model, values[:, columns], test_targets)))
        print(name, "complete", flush=True)
    traces, ranked, charts, manifest = examine(args, models)
    dump(args.out / "conditional_known_mix.csv", results)
    dump(args.out / "conditional_generated_trace.csv", traces)
    dump(args.out / "conditional_future_rank.csv", ranked)
    plot(args.out / "full_condition_tprime.png", charts, manifest["classes"], manifest["queries"])
    meta = dict(reference=str(args.reference), image_start=IMAGE_START, partitions=[FIT, VALID, TEST],
                noise_seed=NOISE_SEED, query_seed=QUERY_SEED, fixed_queries=FIXED, requested_horizons=HORIZONS,
                arms=ARMS, seeds=SEEDS, preview=str(args.preview), states=str(args.states) if args.states else None, threads=2,
                torch=torch.__version__, numpy=np.__version__)
    (args.out / "conditional_time_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(".shared/data/ImageNet/ADM/VIRTUAL_imagenet256_labeled.npz"))
    run(parser.parse_args())
