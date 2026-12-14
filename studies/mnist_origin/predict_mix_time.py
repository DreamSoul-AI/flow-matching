"""Learn the known interpolation time from MNIST states and their original noise."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
import numpy as np

from train import images


SPLIT_SEED = 169000
FIT_SEED, VALID_SEED, TEST_SEED, HALF_SEED = range(169001, 169005)
MODEL_SEEDS = (169100, 169101, 169102)
STEPS = 900
BATCH = 256
FIT_COUNT, VALID_COUNT, TEST_COUNT, HALF_COUNT = 65536, 4096, 10000, 4096
CHECKPOINTS = (300, 600, STEPS)


def describe(state, origin):
    pixels = state.reshape(-1, 28, 28)
    horizontal = pixels[:, :, 1:] - pixels[:, :, :-1]
    vertical = pixels[:, 1:, :] - pixels[:, :-1, :]
    observed = torch.stack((state.mean(1), state.square().mean(1), state.abs().mean(1),
                            horizontal.square().mean((1, 2)), vertical.square().mean((1, 2))), dim=1)
    origin_energy = origin.square().mean(1)
    projection = 1 - (state * origin).mean(1) / origin_energy
    paired = torch.cat((observed, torch.stack((projection, origin.mean(1), origin_energy,
                                               (state - origin).square().mean(1)), dim=1)), dim=1)
    return observed, paired, projection.clamp(0, 1)


def make_examples(targets, seed, *, half=False):
    rng = torch.Generator().manual_seed(seed)
    observed, paired, projection, labels = [], [], [], []
    for target in targets.split(512):
        origin = torch.randn(target.shape, generator=rng)
        label = torch.full((len(target), 1), .5) if half else torch.rand(len(target), 1, generator=rng)
        state = torch.lerp(origin, target, label)
        direction = target - origin
        recovered = ((state - origin) * direction).sum(1) / direction.square().sum(1)
        torch.testing.assert_close(recovered, label[:, 0], atol=3e-7, rtol=0)
        blind, conditional, baseline = describe(state, origin)
        observed.append(blind)
        paired.append(conditional)
        projection.append(baseline)
        labels.append(label[:, 0])
    return tuple(map(torch.cat, (observed, paired, projection, labels)))


def time_regressor(inputs):
    return nn.Sequential(nn.Linear(inputs, 48), nn.SiLU(), nn.Linear(48, 48),
                         nn.SiLU(), nn.Linear(48, 1), nn.Flatten(0), nn.Sigmoid())


def train_model(fit, labels, validation, validation_labels, seed):
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed + 100)
    center = fit.mean(0)
    scale = fit.std(0).clamp_min(1e-6)
    x = (fit - center) / scale
    valid = (validation - center) / scale
    model = time_regressor(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    scores = []
    best = float("inf")
    for step in range(1, STEPS + 1):
        ids = torch.randint(len(x), (BATCH,), generator=batches)
        loss = (model(x[ids]) - labels[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in CHECKPOINTS:
            with torch.no_grad():
                mae = float((model(valid) - validation_labels).abs().mean())
                scores.append(dict(step=step, mae=mae))
            if mae < best:
                best = mae
                checkpoint = {key: value.detach().clone() for key, value in model.state_dict().items()}
                selected = step
    model.load_state_dict(checkpoint)
    return model.eval(), center, scale, dict(selected_step=selected, validation=scores)


def report(method, seed, split, predictions, truth):
    diff = predictions - truth
    error = diff.abs()
    return dict(method=method, seed=seed, test=split, n=len(truth), mean_prediction=float(predictions.mean()),
                bias=float(diff.mean()), mae=float(error.mean()), p90=float(error.quantile(.9)),
                within_001=float((error <= .01).float().mean()), within_005=float((error <= .05).float().mean()))


def plot(out, truth, mixed, half):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), layout="constrained")
    ax = axes[0]
    ax.scatter(truth[:900], mixed[:900], color="#237766", alpha=.4, s=9, edgecolors="none")
    ax.plot([0, 1], [0, 1], color="#596673", linestyle="--", linewidth=1)
    ax.set(title="Unseen MNIST pairs · random t", xlabel="True mix t", ylabel="Predicted t",
           xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax = axes[1]
    ax.hist(half.numpy(), bins=32, color="#237766", alpha=.8)
    ax.axvline(.5, color="#9f502c", linestyle="--", linewidth=1.5, label="True t = 0.5")
    ax.set(title="4,096 unseen pairs · fixed t = 0.5", xlabel="Predicted t", ylabel="Samples")
    ax.legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "predict_t.png", dpi=160)
    plt.close(fig)


def run(out):
    start = perf_counter()
    torch.set_num_threads(2)
    data, train_digest = images("train")
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(SPLIT_SEED))
    valid_ids, fit_ids = order[:VALID_COUNT], order[VALID_COUNT:]
    used_ids = fit_ids[torch.randint(len(fit_ids), (FIT_COUNT,),
                                     generator=torch.Generator().manual_seed(SPLIT_SEED + 5))]
    fit = make_examples(data[used_ids], FIT_SEED)
    valid = make_examples(data[valid_ids], VALID_SEED)
    del data
    out.mkdir(parents=True, exist_ok=False)
    models = []
    for seed in MODEL_SEEDS:
        for column, method in enumerate(("state_only", "with_x0")):
            model, center, scale, log = train_model(fit[column], fit[3], valid[column], valid[3], seed)
            name = f"{method}-{seed}.pt"
            torch.save(dict(weights=model.state_dict(), center=center, scale=scale, target="true_mix_t"), out / name)
            models.append((seed, column, method, model, center, scale, log))
        print(f"Finished Predict-T training seed {seed}", flush=True)

    test_data, test_digest = images("t10k")
    test = make_examples(test_data[:TEST_COUNT], TEST_SEED)
    half = make_examples(test_data[:HALF_COUNT], HALF_SEED, half=True)
    results, chart = [], []
    for split, inputs in (("random_t", test), ("t_0.5", half)):
        _, _, projection, truth = inputs
        results.append(report("noise_projection", "", split, projection, truth))
        for seed, column, method, model, center, scale, _ in models:
            with torch.inference_mode():
                result = model((inputs[column] - center) / scale)
            results.append(report(method, seed, split, result, truth))
            if (seed, method) == (MODEL_SEEDS[0], "with_x0"):
                chart.append(result)
    with (out / "metrics.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    plot(out, test[3], *chart)
    meta = dict(train_sha256=train_digest, test_sha256=test_digest, torch=torch.__version__, numpy=np.__version__,
                split_seed=SPLIT_SEED, training_draw_seed=SPLIT_SEED + 5, fit_seed=FIT_SEED,
                validation_seed=VALID_SEED, test_seed=TEST_SEED, half_seed=HALF_SEED,
                fit_count=FIT_COUNT, valid_count=VALID_COUNT, test_count=TEST_COUNT, half_count=HALF_COUNT,
                batch=BATCH, steps=STEPS, threads=torch.get_num_threads(), seconds=perf_counter() - start,
                validation={f"{method}-{seed}": log for seed, _, method, _, _, _, log in models})
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
