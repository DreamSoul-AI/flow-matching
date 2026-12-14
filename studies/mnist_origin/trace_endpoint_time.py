"""Read T′ at every Euler step using only the predicted endpoint and original noise."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from euler_baseline import forward_euler
from probe_predicted_endpoint_time import load_clocks, read
from time_branches import load_models


COUNT = 512
NOISE_SEEDS = (169200, 169201, 169202)
GRID = tuple(i / 32 for i in range(32))
EXAMPLE_IDS = (0, 1, 2, 3)
DOWN_STEP = .001


def dump(path, rows):
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(scores, model_seeds, clock_seeds):
    steps, paths = [], []
    for m, model_seed in enumerate(model_seeds):
        for c, clock_seed in enumerate(clock_seeds):
            trace = scores[m, c].reshape(len(GRID), -1)
            distribution = np.quantile(trace, (.1, .5, .9), axis=1)
            down = np.diff(trace, axis=0) <= -DOWN_STEP
            for j, t in enumerate(GRID):
                lo, median, hi = distribution[:, j]
                steps.append(dict(model=model_seed, clock=clock_seed, step=j + 1, query_t=t,
                                  samples=trace.shape[1], p10=lo, median=median, p90=hi))
            paths.append(dict(model=model_seed, clock=clock_seed, samples=trace.shape[1],
                              start_median=distribution[1, 0], end_median=distribution[1, -1],
                              median_end_minus_start=np.median(trace[-1] - trace[0]),
                              fraction_ending_higher=np.mean(trace[-1] > trace[0]),
                              fraction_with_down_step=np.mean(down.any(axis=0)),
                              fraction_down_steps=np.mean(down)))
    return steps, paths


def draw(out, scores, model_seeds, clock_seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#146d65", "#a85c37", "#485d9e", "#816936")
    fig, axes = plt.subplots(1, len(model_seeds), figsize=(11.8, 3.55), sharey=True, layout="constrained")
    fig.suptitle("MNIST · T′ of the predicted endpoint over 32 Euler steps", fontsize=14)
    for axis, model_seed, values in zip(axes, model_seeds, scores):
        values = values.reshape(len(clock_seeds), len(GRID), -1)
        distribution = np.quantile(values, (.1, .5, .9), axis=2)
        lo, median, hi = distribution[:, 0]
        axis.fill_between(GRID, lo, hi, color=colors[0], alpha=.18, label="10th–90th percentile")
        axis.plot(GRID, median, color=colors[0], linewidth=2, label=f"Predict-T {clock_seeds[0]} median")
        for i in range(1, len(clock_seeds)):
            axis.plot(GRID, distribution[1, i], color=colors[i], lw=1.2, ls="--",
                      label=f"Predict-T {clock_seeds[i]} median")
        axis.set(xlim=(0, 1), ylim=(.82, 1), title=f"Endpoint model {model_seed}")
    axes[0].set_ylabel("Predicted T′")
    axes[0].legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.supxlabel("Euler query time t")
    for axis in axes:
        axis.grid(alpha=.18)
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "tprime_population.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(len(NOISE_SEEDS), len(model_seeds), figsize=(11.5, 7.2),
                             sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"Individual traces · same four starting noises across each row · Predict-T {clock_seeds[0]}",
                 fontsize=13)
    for i, noise_seed in enumerate(NOISE_SEEDS):
        for m, model_seed in enumerate(model_seeds):
            axis = axes[i, m]
            for color, sample in zip(colors, EXAMPLE_IDS):
                axis.plot(GRID, scores[m, 0, :, i, sample], color=color, label=f"Sample {sample + 1}", lw=1.6)
            axis.set(xlim=(0, 1), ylim=(.82, 1), title=f"Noise batch {noise_seed} · model {model_seed}")
            axis.grid(alpha=.18)
            axis.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.supxlabel("Euler query time t")
    fig.supylabel("Predicted T′")
    fig.savefig(out / "tprime_samples.png", dpi=165)
    plt.close(fig)


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(2)
    starts = [torch.randn((COUNT, 784), generator=torch.Generator().manual_seed(seed)) for seed in NOISE_SEEDS]
    clocks = load_clocks(args.clocks)
    clock_seeds = [clock[0] for clock in clocks]
    all_models, model_seeds = [], []
    for model_seed, net, calls in load_models(args.weights, args.prior):
        model_seeds.append(model_seed)
        model_scores = []
        for origin in starts:
            calls.clear()
            readings = []
            last_output = None

            def observe(state, time):
                nonlocal last_output
                last_output = net(state, time)
                readings.append(torch.stack(read(clocks, last_output, origin)))
                return last_output

            final = forward_euler(observe, origin, GRID)
            assert tuple(calls) == GRID and len(readings) == len(GRID)
            readings = torch.stack(readings, dim=1)
            torch.testing.assert_close(final, last_output, atol=2e-7, rtol=0)
            assert torch.isfinite(readings).all() and ((readings >= 0) & (readings <= 1)).all()
            model_scores.append(readings.numpy())
        all_models.append(np.stack(model_scores, axis=2))
    scores = np.stack(all_models)
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "tprime_traces.npz", scores=scores, model_seeds=model_seeds,
                        clock_seeds=clock_seeds, steps=GRID, noise_seeds=NOISE_SEEDS)
    steps, paths = summarize(scores, model_seeds, clock_seeds)
    dump(args.out / "tprime_steps.csv", steps)
    dump(args.out / "tprime_path_summary.csv", paths)
    draw(args.out, scores, model_seeds, clock_seeds)
    weights = {seed: json.loads((args.prior / f"{seed}.json").read_text())["weights_sha256"] for seed in model_seeds}
    meta = dict(weights=str(args.weights), clocks=str(args.clocks), endpoint_sha256=weights,
                clock_sha256={seed: digest for seed, _, _, _, digest in clocks}, grid=GRID,
                noise_seeds=NOISE_SEEDS, n_per_seed=COUNT, example_indices=EXAMPLE_IDS, down_step=DOWN_STEP,
                torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(),
                seconds=perf_counter() - start)
    (args.out / "trace_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path(".tmp/mnist-origin-v1"))
    parser.add_argument("--clocks", type=Path, default=Path(".tmp/mnist-predict-mix-time-169000"))
    run(parser.parse_args())
