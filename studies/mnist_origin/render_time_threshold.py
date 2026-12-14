"""Locate first high Predict-T scores and replay the corresponding MNIST outputs."""

import argparse
from pathlib import Path

import torch
import numpy as np

from euler_baseline import forward_euler
from probe_predicted_endpoint_time import load_clocks, read
from time_branches import load_models
from trace_endpoint_time import dump


THRESHOLDS = (.985, .99, .995)
DISPLAY_CLOCK = 169101
DISPLAY_STEPS = (8, 16, 24, 32)


def summarize(data):
    rows = []
    for m, model in enumerate(data["model_seeds"]):
        for c, clock in enumerate(data["clock_seeds"]):
            traces = data["scores"][m, c].reshape(len(data["steps"]), -1)
            for cutoff in THRESHOLDS:
                above = traces >= cutoff
                first = above.argmax(0)[above.any(0)] + 1
                counts = {f"step_{step}": int((first == step).sum()) for step in range(1, len(traces) + 1)}
                rows.append(dict(model=model, clock=clock, threshold=cutoff, n=traces.shape[1],
                                 reached=len(first), first_step=int(first.min()) if len(first) else None,
                                 median_first_step=float(np.median(first)) if len(first) else None,
                                 last_first_step=int(first.max()) if len(first) else None,
                                 **counts))
    return rows


def select(data, clock_index):
    examples = []
    for model, label in ((143100, "earliest"), (143101, "earliest"), (143102, "earliest"),
                         (143101, "step_32"), (143102, "step_32"), (143101, "typical")):
        model_index = list(data["model_seeds"]).index(model)
        raw = data["scores"][model_index, clock_index]
        traces = raw.reshape(len(raw), -1)
        hits = (traces >= .99)
        first = np.where(hits.any(0), hits.argmax(0) + 1, len(raw) + 1)
        if label == "typical":
            choice = np.abs(traces[-1] - np.median(traces[-1])).argmin()
            assert first[choice] > len(raw)
            hit_step = None
        else:
            hit_step = int(first.min()) if label == "earliest" else len(raw)
            eligible = np.flatnonzero(first == hit_step)
            order = eligible[np.argsort(traces[-1, eligible], kind="stable")]
            choice = order[len(order) // 2]
        batch, sample = np.unravel_index(choice, raw.shape[1:])
        examples.append(dict(model=model, batch=batch, sample=sample, kind=label, first=hit_step,
                             scores=raw[:, batch, sample], pictures={}))
    return examples


def draw(out, examples):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    headings = ("第 8 步", "第 16 步", "第 24 步", "首次达到 0.99", "第 32 步 · 最终输出")
    with plt.rc_context({"font.family": [*fonts[:1], "DejaVu Sans"]}):
        fig, axes = plt.subplots(len(examples), 6, figsize=(10.9, 9.4), layout="constrained",
                                 gridspec_kw={"width_ratios": (1.12, 1, 1, 1, 1, 1)})
        fig.suptitle("MNIST 生成到哪一步，T′ 才达到 0.99？", fontsize=18)
        for row, case in enumerate(examples):
            side = axes[row, 0]
            hit = case["first"]
            detail = f"第 {hit} 步达标" if hit else "典型未达标样本"
            side.text(.95, .55, f"模型 {case['model']}\n{detail}", ha="right", va="center",
                      fontsize=9, color="#234055", linespacing=1.5)
            side.axis("off")
            for col, (axis, step) in enumerate(zip(axes[row, 1:], (8, 16, 24, hit, 32))):
                axis.axis("off")
                label = f"T′={case['scores'][step-1]:.4f}" if step else "全程未达到"
                if col == 3 and hit:
                    label = f"第 {hit} 步 · {label}"
                if row == 0:
                    label = f"{headings[col]}\n{label}"
                if step:
                    axis.imshow(case["pictures"][step].reshape(28, 28), cmap="gray", vmin=-1,
                                vmax=1, interpolation="nearest")
                    axis.set_title(label, fontsize=9, color="#086b54" if col == 3 else "#23384a")
                else:
                    axis.text(.5, .5, label, ha="center", va="center", fontsize=9, color="#5e6b78")
        fig.savefig(out / "tprime_099_outputs.png", dpi=165)
        plt.close(fig)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    with np.load(args.traces) as source:
        data = {key: source[key] for key in source.files}
    clock_index = list(data["clock_seeds"]).index(DISPLAY_CLOCK)
    clock = [load_clocks(args.clocks)[clock_index]]
    examples = select(data, clock_index)
    grid = tuple(data["steps"])
    for model, net, calls in load_models(args.weights, args.prior):
        for batch, noise_seed in enumerate(data["noise_seeds"]):
            cases = [case for case in examples if (case["model"], case["batch"]) == (model, batch)]
            if not cases:
                continue
            origin = torch.randn((data["scores"].shape[-1], 784), generator=torch.Generator().manual_seed(int(noise_seed)))
            calls.clear()

            def observe(state, time):
                output = net(state, time)
                step = len(calls)
                selected = [case for case in cases if step in DISPLAY_STEPS or step == case["first"]]
                if selected:
                    ids = [case["sample"] for case in selected]
                    new_scores, = read(clock, output[ids], origin[ids])
                    for case, actual in zip(selected, new_scores):
                        np.testing.assert_allclose(float(actual), case["scores"][step - 1], atol=2e-7, rtol=0)
                        case["pictures"][step] = output[case["sample"]].numpy().copy()
                return output

            forward_euler(observe, origin, grid)
            assert tuple(calls) == grid

    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "threshold_counts.csv", summarize(data))
    rows = [dict(model=case["model"], clock=DISPLAY_CLOCK, noise_seed=data["noise_seeds"][case["batch"]],
                 sample_index=case["sample"], selection=case["kind"], first_step=case["first"], shown_step=step,
                 query_time=grid[step - 1], tprime=case["scores"][step - 1])
            for case in examples for step in sorted(case["pictures"])]
    dump(args.out / "threshold_examples.csv", rows)
    draw(args.out, examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path(".tmp/mnist-origin-v1"))
    parser.add_argument("--clocks", type=Path, default=Path(".tmp/mnist-predict-mix-time-169000"))
    run(parser.parse_args())
