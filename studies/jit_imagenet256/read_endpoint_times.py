"""Calibrate an ImageNet pixel-time readout and apply it to stored JiT predictions."""

import argparse
import csv
import json
from pathlib import Path
import zipfile

import torch
import numpy as np


FIT, TEST, SEED = 1536, 512, 169310


def features(value, noise):
    dimensions = (1, 2, 3)
    correlation = (value * noise).mean(dimensions) / noise.square().mean(dimensions)
    projection = 1 - correlation
    horizontal = value[..., 1:] - value[..., :-1]
    vertical = value[..., 1:, :] - value[..., :-1, :]
    return torch.stack((projection, value.mean(dimensions), value.square().mean(dimensions),
                        horizontal.square().mean(dimensions), vertical.square().mean(dimensions)), dim=1)


def reference_batches(path, start, count):
    with zipfile.ZipFile(path) as archive, archive.open("arr_0.npy") as handle:
        assert np.lib.format.read_magic(handle) == (1, 0)
        shape, fortran, kind = np.lib.format.read_array_header_1_0(handle)
        assert 0 <= start <= start + count <= shape[0] and shape[1:] == (256, 256, 3)
        assert not fortran and kind == np.uint8
        stride = 256 * 256 * 3
        handle.seek(handle.tell() + start * stride)
        for i in range(0, count, 16):
            batch = min(16, count - i)
            data = np.frombuffer(handle.read(batch * stride), dtype=np.uint8).reshape(batch, 256, 256, 3).copy()
            yield torch.from_numpy(data).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)


def known_pairs(path, start, count, seed):
    rng = torch.Generator().manual_seed(seed)
    for i, clean in enumerate(reference_batches(path, start, count)):
        noise = torch.randn(clean.shape, generator=rng)
        t = torch.rand((len(clean),), generator=rng)
        if i % 2 == 0:
            t = .94 + .06 * t
        yield clean, noise, t


def known_mixes(path, *, start=0, count=FIT + TEST, seed=SEED):
    inputs, labels = [], []
    for clean, noise, t in known_pairs(path, start, count, seed):
        inputs.append(features(torch.lerp(noise, clean, t[:, None, None, None]), noise))
        labels.append(t)
    return torch.cat(inputs).double().numpy(), torch.cat(labels).double().numpy()


def design(values, center, scale):
    fixed = (values - center) / scale
    return np.column_stack((np.ones(len(fixed)), fixed, fixed[:, :1] * fixed))


def plot(out, values, labels, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.0), sharey=True, layout="constrained")
    for ax, (cfg, readings) in zip(axes, values.items()):
        for sample, (_, name) in enumerate(labels):
            ax.plot(grid, readings[:, sample], label=name, lw=1.5)
        ax.axhline(.99, ls="--", color="#666666", linewidth=1)
        ax.set(title=f"CFG {cfg}", xlabel="Euler query time t", xlim=(0, 1))
        ax.grid(alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Predict-T readout on endpoint")
    axes[0].legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.savefig(out, dpi=165)
    plt.close(fig)


def run(args):
    torch.set_num_threads(2)
    rows, t = known_mixes(args.reference)
    center, scale = rows[:FIT].mean(0), rows[:FIT].std(0)
    x = design(rows, center, scale)
    train = x[:FIT]
    penalty = np.eye(train.shape[1]) * 1e-2
    weight = np.linalg.solve(train.T @ train + penalty, train.T @ (t[:FIT] - rows[:FIT, 0]))
    pred = (rows[:, 0] + x @ weight).clip(0, 1)
    control = rows[:, 0].clip(0, 1)
    subset = np.arange(len(rows)) >= FIT
    errors = {}
    for label, keep in (("all", subset), ("near_1", subset & (t >= .98))):
        errors[label] = dict(n=int(keep.sum()), learned_mae=float(np.abs(pred[keep] - t[keep]).mean()),
                             projection_mae=float(np.abs(control[keep] - t[keep]).mean()))
    accepted = errors["all"]["learned_mae"] < .01 and errors["near_1"]["learned_mae"] < .005
    args.out.mkdir(parents=True, exist_ok=False)
    values = {}
    trace = []
    preview = json.loads((args.preview / "meta.json").read_text(encoding="utf8"))
    if accepted:
        noise = torch.from_numpy(np.load(args.preview / "initial.npy"))
        for cfg in (1, 3):
            output = np.load(args.preview / f"endpoint_cfg{cfg}.npy", mmap_mode="r")
            raw = np.stack([features(torch.from_numpy(value.copy()), noise).double().numpy() for value in output])
            readings = []
            for i, step in enumerate(raw):
                score = (step[:, 0] + design(step, center, scale) @ weight).clip(0, 1)
                readings.append(score)
                trace.extend(dict(cfg=cfg, call=i + 1, query_time=preview["queries"][i], image=image + 1,
                                  class_id=preview["classes"][image][0], tprime=value, projection=step[image, 0])
                             for image, value in enumerate(score))
            values[cfg] = np.stack(readings)
        with (args.out / "tprime_by_call.csv").open("w", newline="", encoding="utf8") as handle:
            writer = csv.DictWriter(handle, fieldnames=trace[0].keys())
            writer.writeheader()
            writer.writerows(trace)
        plot(args.out / "jit_tprime.png", values, preview["classes"], preview["queries"])
    record = dict(reference=str(args.reference), fit=FIT, test=TEST, seed=SEED, calibrated=accepted,
                  center=center.tolist(), scale=scale.tolist(), weights=weight.tolist(), tests=errors,
                  preview=str(args.preview), torch=torch.__version__, numpy=np.__version__)
    (args.out / "time_calibration.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(json.dumps(errors), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(".shared/data/ImageNet/ADM/VIRTUAL_imagenet256_labeled.npz"))
    run(parser.parse_args())
