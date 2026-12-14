"""Draw offline T′ reference profiles on known MNIST image/noise pairs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from time_branches import load_models, predict
from train import images, torch


QUERIES = (.125, .25, .5, .75, .875, .96875)
SHOW = (.25, .5, .875)
RADIUS = .02
COUNT = 512
IMAGE_SEED = 168200
NOISE_SEED = 168201


def geometry(origin, target, prediction):
    reference = target - origin
    displacement = prediction - origin
    length_sq = np.einsum("ij,ij->i", reference, reference)
    dot = np.einsum("ij,ij->i", reference, displacement)
    predicted_sq = np.einsum("ij,ij->i", displacement, displacement)
    center = dot / length_sq
    perpendicular_sq = np.maximum(predicted_sq / length_sq - center**2, 0)
    nearest_time = np.clip(center, 0, 1)
    nearest_distance = np.sqrt(perpendicular_sq + (nearest_time - center)**2)
    half = np.sqrt(np.maximum(RADIUS**2 - perpendicular_sq, 0))
    lower = np.clip(center - half, 0, 1)
    upper = np.clip(center + half, 0, 1)
    scale = np.divide(dot, predicted_sq, out=np.ones_like(dot), where=predicted_sq > 0)
    endpoint_time = 1 / np.clip(scale, 1, 20)
    return center, perpendicular_sq, nearest_time, nearest_distance, lower, upper, endpoint_time


def draw_examples(out, cases, model_seed, image_id):
    fig = plt.figure(figsize=(13.2, 7.8), layout="constrained")
    grid = fig.add_gridspec(len(SHOW), 5, width_ratios=[4.1, 1, 1, 1, 1])
    fig.suptitle(f"MNIST · Where does the endpoint prediction land?\n"
                 f"Fixed noise and test image {image_id} · model seed {model_seed}", fontsize=16)
    times = np.linspace(0, 1, 401)
    chart_axes = []
    for row, query in enumerate(SHOW):
        picture, center, perpendicular_sq, nearest_time, nearest_distance, lower, upper, endpoint_time = cases[query]
        ax = fig.add_subplot(grid[row, 0])
        chart_axes.append(ax)
        ax.plot(times, np.sqrt(perpendicular_sq + (times - center)**2), color="#2c5278", linewidth=2)
        ax.axhspan(0, RADIUS, color="#007d70", alpha=.12, label="Within 2% tolerance")
        ax.scatter(nearest_time, nearest_distance, color="#2c5278", s=34, zorder=3, label="Nearest T′")
        ax.axvline(endpoint_time, color="#b85e2e", linestyle="--", lw=1.3, label="Best endpoint T′ (Oracle)")
        if upper > lower:
            ax.axvspan(lower, upper, color="#007d70", alpha=.3)
        match = f"match [{lower:.3f}, {upper:.3f}]" if upper > lower else "no path match"
        ax.set(title=f"Input t = {query:g}  ·  {match}  ·  minimum distance {nearest_distance:.1%}",
               xlim=(0, 1), ylim=(0, None), ylabel="Relative distance")
        ax.grid(axis="y", alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
        for col, (img, label) in enumerate(zip(picture, ("Current Xₜ", "Model output", "Nearest path image", "True X₁")), 1):
            tile = fig.add_subplot(grid[row, col])
            tile.imshow(img.reshape(28, 28), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            tile.set_title(label, fontsize=9)
            tile.axis("off")
    chart_axes[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    chart_axes[-1].set_xlabel("Candidate T′ on the paired reference line")
    fig.savefig(out / "mnist_examples.png", dpi=160)
    plt.close(fig)


def draw_plain_example(out, cases, noise):
    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    with plt.rc_context({"font.family": [*fonts[:1], "DejaVu Sans"]}):
        fig = plt.figure(figsize=(11, 8.2), facecolor="#f7f9fb", layout="constrained")
        grid = fig.add_gridspec(4, 5, height_ratios=(1.05, 1, 1.05, 1.28))
        fig.suptitle("同一张数字图，模型输出能在参考线上找到吗？", fontsize=20, color="#192f43")
        reference = [noise, *(cases[t][0][0] for t in SHOW), cases[SHOW[0]][0][3]]
        labels = ["固定噪声\nt = 0", *(f"混入 {t:.1%} 的真图\nt = {t:g}" for t in SHOW), "真实图像\nt = 1"]
        for col, (pixels, label) in enumerate(zip(reference, labels)):
            ax = fig.add_subplot(grid[0, col])
            ax.imshow(pixels.reshape(28, 28), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_title(label, fontsize=10, color="#263d51")
            ax.axis("off")

        for row, label in ((1, "模型输出\n分别输入上方三张混合图"), (2, "参考线上最像的一张\n遍历全部混合比例")):
            ax = fig.add_subplot(grid[row, 0])
            ax.text(.95, .53, label, ha="right", va="center", fontsize=10, color="#263d51", linespacing=1.55)
            ax.axis("off")
        for col, t in enumerate(SHOW, 1):
            images, _, _, nearest_time, *_ = cases[t]
            for row in (1, 2):
                ax = fig.add_subplot(grid[row, col])
                ax.imshow(images[row].reshape(28, 28), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
                if row == 2:
                    ax.set_title(f"最近 T′ = {nearest_time:.3f}", fontsize=10, color="#263d51")
                ax.axis("off")

        note = fig.add_subplot(grid[1:3, 4])
        note.text(.06, .50, "换 T′ 只会改变\n噪声和真图的混合比例。\n\n找到最像的一张后，\n还要检查实际差多远。",
                  ha="left", va="center", fontsize=11, color="#263d51", linespacing=1.5)
        note.axis("off")
        ax = fig.add_subplot(grid[3, :])
        ax.set_facecolor("white")
        distances = [cases[t][4] * 100 for t in SHOW]
        cutoff = RADIUS * 100
        ax.axvspan(0, cutoff, color="#c5ebdb", zorder=0)
        ax.axvline(cutoff, color="#197a5c", linewidth=1.3, zorder=3)
        ax.barh(range(len(SHOW)), distances, color="#b65b35", height=.36, zorder=2)
        for row, distance in enumerate(distances):
            status = "匹配" if cases[SHOW[row]][6] > cases[SHOW[row]][5] else "无匹配"
            ax.text(distance + .45, row, f"{distance:.1f}%  {status}", va="center", fontsize=10, color="#713720")
        ax.set(yticks=range(len(SHOW)), yticklabels=[f"输入 t = {t:g}" for t in SHOW], xlim=(0, 37),
               xlabel="与最像参考图的距离，占整条参考线长度的百分比")
        ax.set_title(f"绿色区域以内才算匹配，容差是 {cutoff:g}%", loc="left", fontsize=11, color="#197a5c")
        ax.set_xticks((0, 10, 20, 30), labels=("0%", "10%", "20%", "30%"))
        ax.invert_yaxis()
        ax.grid(axis="x", color="#e5eaf0", zorder=1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        fig.savefig(out / "mnist_plain_example.png", dpi=165)
        plt.close(fig)


def draw_summary(out, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    fig.suptitle("MNIST · 512 test image/noise pairs per model", fontsize=15)
    colors = ("#24557d", "#078271", "#b8642f")
    for color, model in zip(colors, dict.fromkeys(row["model"] for row in rows)):
        selected = [row for row in rows if row["model"] == model]
        times = [row["input_time"] for row in selected]
        median = [row["distance_p50"] for row in selected]
        axes[0].plot(times, median, marker="o", color=color, label=str(model))
        axes[0].fill_between(times, [row["distance_p10"] for row in selected],
                             [row["distance_p90"] for row in selected], color=color, alpha=.09)
        axes[1].plot(times, [row["endpoint_tprime_p50"] for row in selected], marker="o", color=color)
    axes[0].axhline(RADIUS, lw=1, ls="--", color="#67747e", label="2% tolerance")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set(title="Distance to closest point on the paired path", ylabel="Relative distance", ylim=(0, None))
    axes[1].set(title="T′ that minimizes endpoint error", ylabel="Oracle T′ · median")
    axes[1].set_ylim(top=1.005)
    for ax in axes:
        ax.set(xlim=(.08, 1), xlabel="Input time t")
        ax.grid(axis="y", alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "mnist_summary.png", dpi=160)
    plt.close(fig)


def draw_probability(out, control_interval, model_interval, model_seed, image_id):
    edges = np.linspace(0, 1, 65)
    fig, (time_ax, missing_ax) = plt.subplots(1, 2, figsize=(9, 3.5),
                                            width_ratios=(3.2, 1.5), layout="constrained")
    fig.suptitle(f"MNIST · Oracle time probabilities at t = 0.5\n"
                 f"Test image {image_id} · model seed {model_seed}", fontsize=13)
    colors = ("#007d70", "#b85e2e")
    no_match = []
    for (lower, upper), label, color in zip((control_interval, model_interval),
                                           ("Known on-path input Xₜ", "Model output"), colors):
        overlap = np.maximum(np.minimum(edges[1:], upper) - np.maximum(edges[:-1], lower), 0)
        duration = float(overlap.sum())
        mass = overlap / duration if duration else overlap
        no_match.append(float(duration == 0))
        np.testing.assert_allclose(mass.sum() + no_match[-1], 1, atol=1e-10)
        time_ax.stairs(mass * (len(edges) - 1), edges, color=color, label=label, linewidth=2, zorder=4)
    time_ax.set(xlim=(0, 1), ylim=(0, None), xlabel="Candidate T′", ylabel="Probability density",
                title="64 candidate intervals")
    time_ax.legend(frameon=False, fontsize=8)
    missing_ax.bar((0, 1), no_match, color=colors, width=.56)
    for i, probability in enumerate(no_match):
        missing_ax.text(i, probability + .035, f"{probability:.0%}", ha="center", fontsize=10)
    missing_ax.set(ylim=(0, 1.16), title="No-match probability", xticks=(0, 1),
                   xticklabels=("On-path input", "Model output"), yticks=(0, .5, 1),
                   yticklabels=("0%", "50%", "100%"))
    for ax in (time_ax, missing_ax):
        ax.grid(axis="y", alpha=.15, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "mnist_candidate_probability.png", dpi=170)
    plt.close(fig)


@torch.inference_mode()
def run(out, weights, prior):
    torch.set_num_threads(2)
    data, digest = images("t10k")
    assert json.loads((prior / "eval.json").read_text())["test_sha256"] == digest
    ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(IMAGE_SEED))[:COUNT]
    target = data[ids]
    initial = torch.randn(target.shape, generator=torch.Generator().manual_seed(NOISE_SEED))
    origin, paired = initial.numpy().astype(float), target.numpy().astype(float)
    rows, cases, probability_case = [], {}, None
    q = (.1, .5, .9)
    for index, (model_seed, model, calls) in enumerate(load_models(weights, prior)):
        for query in QUERIES:
            state = torch.lerp(initial, target, query)
            prediction = predict(model, state, query).numpy().astype(float)
            expected = geometry(origin, paired, state.numpy().astype(float))
            np.testing.assert_allclose(expected[2], query, atol=1e-7)
            np.testing.assert_array_less(expected[3], RADIUS)
            center, orthogonal, nearest, distance, lower, upper, best = geometry(origin, paired, prediction)
            assert np.isfinite(distance).all() and np.isfinite(best).all()
            np.testing.assert_array_equal(upper > lower, distance < RADIUS)
            d10, d50, d90 = np.quantile(distance, q)
            t10, t50, t90 = np.quantile(best, q)
            baseline_mse = np.square(prediction - paired).mean()
            reconstructed = origin + (prediction - origin) / best[:, None]
            oracle_mse = np.square(reconstructed - paired).mean()
            assert oracle_mse <= baseline_mse + 1e-12
            rows.append(dict(model=model_seed, input_time=query, n=COUNT, matches=int((upper > lower).sum()),
                             distance_p10=d10, distance_p50=d50, distance_p90=d90,
                             nearest_tprime_p50=np.median(nearest), endpoint_tprime_p10=t10,
                             endpoint_tprime_p50=t50, endpoint_tprime_p90=t90,
                             baseline_mse=baseline_mse, oracle_mse=oracle_mse,
                             oracle_relative_gain=1 - oracle_mse / baseline_mse))
            if index == 0 and query in SHOW:
                ref_image = origin[0] + nearest[0] * (paired[0] - origin[0])
                cases[query] = ((state[0].numpy(), prediction[0], ref_image, paired[0]),
                                center[0], orthogonal[0], nearest[0], distance[0], lower[0], upper[0], best[0])
            if index == 0 and query == .5:
                control_lower, control_upper = expected[4:6]
                probability_case = ((control_lower[0], control_upper[0]), (lower[0], upper[0]))
        assert calls == list(QUERIES)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "mnist_summary.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(weights=str(weights), prior=str(prior), test_sha256=digest, image_seed=IMAGE_SEED,
                noise_seed=NOISE_SEED, example_test_id=int(ids[0]), queries=QUERIES, relative_radius=RADIUS)
    (out / "mnist_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    draw_examples(out, cases, rows[0]["model"], int(ids[0]))
    draw_plain_example(out, cases, origin[0])
    draw_summary(out, rows)
    draw_probability(out, *probability_case, rows[0]["model"], int(ids[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", type=Path, default=Path(".tmp/mnist-origin-v1"))
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.weights, args.prior)
