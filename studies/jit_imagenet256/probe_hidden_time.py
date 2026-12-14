"""Compare frozen JiT patch features with pixel features on two distinct targets."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.functional import avg_pool2d
import numpy as np
from scipy.stats import spearmanr

from compare_time_conditions import FIXED, HORIZONS, conditions
from preview_endpoints import load_model
from read_endpoint_times import reference_batches
from train_endpoint_time import IMAGE_START, FIT, VALID, dump


LAYERS = (6, 10)
COUNTS = (192, 48, 96)
SPLITS = (IMAGE_START, IMAGE_START + FIT, IMAGE_START + FIT + VALID)
SEED = 169340
DEVICE = "cuda"


class HiddenFeatures:
    def __init__(self, model):
        self.model = model
        self.values = {}
        generator = torch.Generator().manual_seed(SEED)
        projection, _ = torch.linalg.qr(torch.randn(768, 8, generator=generator))
        self.projection = projection.to(DEVICE)
        self.handles = [model.blocks[index].register_forward_hook(self.capture(index)) for index in LAYERS]

    def capture(self, index):
        def hook(_module, _inputs, output):
            tokens = output[:, -256:].float() @ self.projection
            tokens = tokens.reshape(len(tokens), 16, 16, -1)
            mean = tokens.mean((1, 2))
            spread = tokens.std((1, 2), unbiased=False)
            contrast = (tokens[:, 1:] - tokens[:, :-1]).abs().mean((1, 2))
            self.values[index] = torch.cat((mean, spread, contrast), dim=1).cpu()
        return hook

    @torch.inference_mode()
    def __call__(self, images, query):
        self.values.clear()
        unconditional = torch.full((len(images),), 1000, device=DEVICE, dtype=torch.long)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            self.model(images.to(DEVICE), query.to(DEVICE), unconditional, return_dict=False)
        return torch.cat([self.values[index] for index in LAYERS], dim=1)

    def close(self):
        for handle in self.handles:
            handle.remove()


def known_features(reference, hidden):
    rng = torch.Generator().manual_seed(SEED + 1)
    arrays = []
    for start, count in zip(SPLITS, COUNTS):
        blocks = []
        for images in reference_batches(reference, start, count):
            for clean in images.split(8):
                noise = torch.randn(clean.shape, generator=rng)
                query = torch.tensor(FIXED)[torch.randint(len(FIXED), (len(clean),), generator=rng)]
                state = torch.lerp(noise, clean, query[:, None, None, None])
                h = hidden(state, query)
                labels = (torch.rand(len(clean), generator=rng), torch.full_like(query, .5),
                          torch.full_like(query, .99))
                for label in labels:
                    observed = torch.lerp(noise, clean, label[:, None, None, None])
                    base = conditions(noise, query, state, observed)
                    blocks.append(torch.column_stack((base, h, label, query)))
        arrays.append(torch.cat(blocks).numpy().astype(float))
    return arrays


def generated_features(args, hidden, manifest):
    noise = torch.from_numpy(np.load(args.preview / "initial.npy"))
    features, targets = [], []
    with np.load(args.states) as cache:
        np.testing.assert_array_equal(cache["initial"], noise.numpy())
        np.testing.assert_array_equal(cache["current_t"], manifest["queries"])
        for cfg in (1, 3):
            saved = np.load(args.preview / f"endpoint_cfg{cfg}.npy", mmap_mode="r")
            pooled = torch.stack([avg_pool2d(torch.from_numpy(raw.copy()), 4) for raw in saved])
            states = cache[f"cfg{cfg}"]
            for query in FIXED:
                index = manifest["queries"].index(query)
                q = torch.full((len(noise),), query)
                state = torch.from_numpy(states[index])
                observed = torch.from_numpy(saved[index].copy())
                h = hidden(state, q)
                features.append(torch.column_stack((conditions(noise, q, state, observed), h)))
                targets.append(torch.stack([(pooled[index + horizon] - pooled[index]).abs().mean((1, 2, 3))
                                            for horizon in HORIZONS], dim=1))
    return torch.stack(features).numpy().astype(float), torch.stack(targets).numpy().astype(float)


def ridge(fit, target, evaluate, alpha):
    center = fit.mean(0)
    scale = np.maximum(fit.std(0), 1e-8)
    x = (fit - center) / scale
    coef = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ (target - target.mean(0)))
    return ((evaluate - center) / scale) @ coef + target.mean(0)


def validate_mix(data):
    training, validation, test = data
    rows = []
    for method, columns in (("pixel", slice(0, 12)), ("pixel_hidden", slice(0, -2))):
        fit = training[:, columns]
        baseline = training[:, 0]
        target = training[:, -2] - baseline
        scores = []
        for alpha in (1., 10., 100.):
            score = validation[:, 0] + ridge(fit, target, validation[:, columns], alpha)
            scores.append((float(np.mean(np.abs(score - validation[:, -2]))), alpha))
        valid, alpha = min(scores)
        score = np.clip(test[:, 0] + ridge(fit, target, test[:, columns], alpha), 0, 1)
        for label, mask in (("all", np.ones(len(test), dtype=bool)), ("near_1", test[:, -2] >= .98)):
            error = np.abs(score[mask] - test[mask, -2])
            rows.append(dict(method=method, split=label, n=len(error), alpha=alpha, validation_mae=valid,
                             mae=float(error.mean()), p90=float(np.quantile(error, .9))))
    return rows


def compare_future(features, targets, manifest):
    rows, predictions = [], []
    for method, columns in (("pixel", slice(0, 12)), ("pixel_hidden", slice(None))):
        for group, (x, future) in enumerate(zip(features, targets)):
            cfg = (1, 3)[group // len(FIXED)]
            query = FIXED[group % len(FIXED)]
            # Include both CFGs when fitting, but hold the same origin out of both.
            pair = features[group % len(FIXED)::len(FIXED), :, columns]
            pair_targets = targets[group % len(FIXED)::len(FIXED)]
            scores = []
            for image in range(len(x)):
                keep = np.arange(len(x)) != image
                train_x, train_y = pair[:, keep], pair_targets[:, keep]
                # Remove the CFG-specific training mean before fitting the shared slopes.
                x_mean, y_mean = train_x.mean(1, keepdims=True), train_y.mean(1, keepdims=True)
                cfg_index = group // len(FIXED)
                heldout = x[image:image + 1, columns] - x_mean[cfg_index]
                value = ridge((train_x - x_mean).reshape(-1, train_x.shape[-1]),
                              (train_y - y_mean).reshape(-1, len(HORIZONS)), heldout, alpha=10.)
                scores.append(value[0] + y_mean[cfg_index, 0])
            scores = np.stack(scores)
            for j, horizon in enumerate(HORIZONS):
                rho = float(spearmanr(scores[:, j], future[:, j]).statistic) if np.ptp(scores[:, j]) else None
                rows.append(dict(method=method, cfg=cfg, query=query, horizon=horizon, origins=len(x),
                                 mae=float(np.abs(scores[:, j] - future[:, j]).mean()), rho=rho))
                predictions.extend(dict(method=method, cfg=cfg, query=query, horizon=horizon, class_id=label[0],
                                        predicted=float(value), observed=float(target))
                                   for label, value, target in zip(manifest["classes"], scores[:, j], future[:, j]))
    return rows, predictions


def frozen_rank(path, targets, manifest):
    with path.open(encoding="utf8", newline="") as handle:
        records = [row for row in csv.DictReader(handle) if row["method"] == "full"]
    rows = []
    for group, future in enumerate(targets):
        cfg = (1, 3)[group // len(FIXED)]
        query = FIXED[group % len(FIXED)]
        values = []
        for label, _ in manifest["classes"]:
            scores = [float(row["tprime"]) for row in records if (int(row["cfg"]), float(row["query"]),
                                                                  int(row["class_id"])) == (cfg, query, label)]
            assert len(scores) == 3
            values.append(-np.mean(scores))
        for i, horizon in enumerate(HORIZONS):
            rho = float(spearmanr(values, future[:, i]).statistic)
            rows.append(dict(method="existing_tprime", cfg=cfg, query=query, horizon=horizon,
                             origins=len(values), mae=None, rho=rho))
    return rows


def run(args):
    torch.set_num_threads(2)
    started = perf_counter()
    manifest = json.loads((args.preview / "meta.json").read_text(encoding="utf8"))
    cache = args.out / "hidden_features.npz"
    if args.feature_cache:
        with np.load(args.feature_cache) as src:
            known = [src[split] for split in ("fit", "validation", "test")]
            features, targets = src["features"], src["targets"]
        code_sha = None
    else:
        model, code_sha = load_model(args.checkpoint_dir)
        hidden = HiddenFeatures(model)
        try:
            features, targets = generated_features(args, hidden, manifest)
            print("Generated-state features complete", flush=True)
            known = known_features(args.reference, hidden)
        finally:
            hidden.close()
        print("Known-mixture features complete", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(cache, fit=known[0], validation=known[1], test=known[2], features=features, targets=targets)
    mix = validate_mix(known)
    future, scores = compare_future(features, targets, manifest)
    if args.time_scores:
        future.extend(frozen_rank(args.time_scores, targets, manifest))
    dump(args.out / "hidden_mix.csv", mix)
    dump(args.out / "hidden_future.csv", future)
    dump(args.out / "hidden_future_predictions.csv", scores)
    meta = dict(layers=LAYERS, layer_index="zero-based", pooled_dimensions=48, seed=SEED, queries=FIXED,
                horizons=HORIZONS, clip_ratio_sets=[.5, .99], starts=SPLITS, unique_images=COUNTS,
                device="cuda features, CPU regression" if code_sha else "CPU cached features",
                checkpoint=manifest["weight_sha256"], model_code_sha256=code_sha, seconds=perf_counter()-started,
                preview=str(args.preview), states=str(args.states), reference=str(args.reference),
                feature_cache=str(args.feature_cache) if args.feature_cache else None,
                existing_time_scores=str(args.time_scores) if args.time_scores else None)
    (args.out / "hidden_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--time-scores", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(".shared/data/ImageNet/ADM/VIRTUAL_imagenet256_labeled.npz"))
    args = parser.parse_args()
    if not (args.checkpoint_dir or args.feature_cache):
        parser.error("provide --checkpoint-dir or --feature-cache")
    run(args)
