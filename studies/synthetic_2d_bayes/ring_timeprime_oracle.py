"""Compare geometric and endpoint-loss time labels with frozen Ring predictors."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student

from benchmark_low_nfe import N, TEST, dump, radii, query
from low_nfe_ring import load_field, torch


STEPS = 32
SNAPSHOTS = (2, 4, 8, 16, 24, 28, 31)
MIN_TIME = 0.05
EPS = 1e-12
METHODS = ("raw", "clock", "geometric", "endpoint", "endpoint_extended")


def inner(left, right):
    return np.einsum("ij,ij->i", left, right)


def project(vector, direction):
    norm2 = inner(direction, direction)
    return np.divide(inner(vector, direction), norm2,
                     out=np.full(len(vector), np.nan), where=norm2 > EPS)


def labels(x0, x, target, prediction, time):
    u = prediction - x0
    d = target - x0
    current = (x - x0) / time
    geometric = project(u, d)
    clock = project(u, current)
    optimal_scale = project(d, u)
    return u, d, current, clock, geometric, optimal_scale


def errors(u, d, scale):
    difference = u * np.asarray(scale)[..., None] - d
    return inner(difference, difference)


def clipped_scale_from_time(value):
    return 1 / np.clip(np.where(value > 0, value, 1.0), MIN_TIME, 1.0)


def evaluate(x0, x, target, prediction, time, verify=False):
    u, d, current, clock, geometric, optimal_scale = labels(x0, x, target, prediction, time)
    scale = np.nan_to_num(optimal_scale, nan=1.0)
    bounded = np.clip(scale, 1.0, 1 / MIN_TIME)
    extended = np.clip(scale, 0.5, 1 / MIN_TIME)
    scores = dict(
        raw=errors(u, d, 1.0),
        clock=errors(u, d, clipped_scale_from_time(clock)),
        geometric=errors(u, d, clipped_scale_from_time(geometric)),
        endpoint=errors(u, d, bounded),
        endpoint_extended=errors(u, d, extended),
        current_chord=errors(current, d, 1.0),
    )
    assert np.all(scores["endpoint"] <= scores["raw"] + 1e-10)
    assert np.all(scores["endpoint"] <= scores["geometric"] + 1e-10)
    assert np.all(scores["endpoint"] <= scores["clock"] + 1e-10)
    assert np.all(scores["endpoint_extended"] <= scores["endpoint"] + 1e-10)

    valid = np.isfinite(geometric)
    parallel2 = np.where(valid, (geometric - 1)**2 * inner(d, d), 0.0)
    orthogonal = u - np.nan_to_num(geometric)[:, None] * d
    orthogonal2 = inner(orthogonal, orthogonal)
    np.testing.assert_allclose((parallel2 + orthogonal2)[valid], scores["raw"][valid], atol=1e-12)
    if verify:
        grid = np.geomspace(1, 1 / MIN_TIME, 2049)
        loss = np.square(u[:128, None, :] * grid[None, :, None] - d[:128, None, :]).sum(axis=2)
        assert np.all(scores["endpoint"][:128] <= loss.min(axis=1) + 1e-10)

    joint = np.isfinite(optimal_scale) & (optimal_scale > 0) & valid
    return dict(
        **{f"mse_{key}": value.mean() for key, value in scores.items()},
        mse_parallel=parallel2.mean(),
        mse_orthogonal=orthogonal2.mean(),
        clock_degenerate=np.mean(~np.isfinite(clock)),
        true_chord_degenerate=np.mean(~valid),
        prediction_chord_degenerate=np.mean(~np.isfinite(optimal_scale)),
        true_chord_short=np.mean(inner(d, d) < 0.05**2),
        prediction_chord_short=np.mean(inner(u, u) < 0.05**2),
        geometric_reverse=np.mean(geometric <= 0),
        geometric_small_positive=np.mean((geometric > 0) & (geometric < MIN_TIME)),
        geometric_above_one=np.mean(geometric > 1),
        endpoint_reverse=np.mean(optimal_scale <= 0),
        endpoint_at_raw=np.mean(optimal_scale <= 1),
        endpoint_at_floor=np.mean(optimal_scale >= 1 / MIN_TIME),
        clock_rejected=np.mean((clock <= 0) | ~np.isfinite(clock)),
        clock_floored=np.mean((clock > 0) & (clock < MIN_TIME)),
        clock_above_one=np.mean(clock > 1),
        oracle_label_mean_abs_gap=np.mean(abs(geometric[joint] - 1 / optimal_scale[joint])),
        oracle_label_count=joint.sum(),
    )


def teacher_target(seed):
    rng = np.random.default_rng(seed + 10000)
    angle = rng.uniform(0, 2 * np.pi, N)
    return rng.normal(2.0, 0.08, (N, 1)) * np.column_stack((np.cos(angle), np.sin(angle)))


@torch.inference_mode()
def collect(net, model, x0, independent, mapped):
    rows = []
    radius = np.linalg.norm(x0, axis=1, keepdims=True)
    direction = x0 / radius
    z = torch.from_numpy(radius.astype(np.float32))

    def record(kind, step, current, target, prediction):
        snapshot = step / STEPS
        for index, seed in enumerate(TEST):
            section = slice(index * N, (index + 1) * N)
            stats = evaluate(x0[section], current[section], target[section],
                             prediction[section], snapshot, verify=index == 0)
            if kind == "teacher":
                assert stats["mse_current_chord"] < 1e-24
            rows.append(dict(kind=kind, model=model, seed=seed, time=snapshot, n=N, **stats))

    for step in range(STEPS):
        snapshot = step / STEPS
        if step in SNAPSHOTS:
            prediction = net(z, torch.full_like(z, snapshot))
            record("euler", step, z.numpy() * direction, mapped, prediction.numpy() * direction)
            velocity = (prediction - z) / (1.0 - snapshot)
            x = (1 - snapshot) * x0 + snapshot * independent
            x_tensor = torch.from_numpy(x.astype(np.float32))
            times = torch.full((len(x), 1), snapshot)
            p = net.endpoint(x_tensor, times).numpy().astype(np.float64)
            record("teacher", step, x, independent, p)
        else:
            velocity = query(net, z, snapshot)
        z = z + velocity / STEPS
    return rows


def summarize(rows):
    summary = []
    for kind in ("teacher", "euler"):
        for step in SNAPSHOTS:
            time = step / STEPS
            group = [row for row in rows if (row["kind"], row["time"]) == (kind, time)]
            metrics = {key: np.mean([row[key] for row in group])
                       for key in group[0] if key not in ("kind", "time", "model", "seed", "n")}
            record = dict(kind=kind, time=time, pairs=sum(row["n"] for row in group), **metrics)
            for key in METHODS[1:]:
                metric = f"mse_{key}"
                paired = np.array([np.mean([row[metric] - row["mse_raw"] for row in group
                                           if row["seed"] == seed]) for seed in TEST])
                half = student.ppf(.975, len(paired) - 1) * paired.std(ddof=1) / np.sqrt(len(paired))
                record[f"gain_{key}"] = -paired.mean() / record["mse_raw"]
                record[f"delta_{key}_lo"] = paired.mean() - half
                record[f"delta_{key}_hi"] = paired.mean() + half
                record[f"delta_{key}_m112100"] = np.mean(
                    [row[metric] - row["mse_raw"] for row in group if row["model"] == 112100])
                record[f"delta_{key}_m112101"] = np.mean(
                    [row[metric] - row["mse_raw"] for row in group if row["model"] == 112101])
                record[f"delta_{key}_m112102"] = np.mean(
                    [row[metric] - row["mse_raw"] for row in group if row["model"] == 112102])
            summary.append(record)
    return summary


def plot(summary, output):
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    method_names = ("Raw endpoint", "Current direction", "Geometric oracle",
                    "Loss oracle [0.05, 1]", "Loss oracle [0.05, 2]")
    for column, (kind, title) in enumerate((("teacher", "Independent teacher pairs"),
                                            ("euler", "Euler + radial transport reference"))):
        group = [row for row in summary if row["kind"] == kind]
        times = [row["time"] for row in group]
        for key, name in zip(METHODS, method_names):
            axes[0, column].plot(times, [row[f"mse_{key}"] for row in group], ".-", label=name)
        axes[0, column].set(title=title, ylabel="Squared endpoint error", yscale="log")
        ax = axes[1, column]
        ax.plot(times, [100 * row["mse_orthogonal"] / row["mse_raw"] for row in group],
                ".-", label="Error energy off-axis")
        ax.plot(times, [100 * row["geometric_reverse"] for row in group], ".-", label="Reverse")
        ax.plot(times, [100 * row["geometric_above_one"] for row in group], ".-", label="Geometric time > 1")
        ax.set(xlabel="Model input time", ylabel="Percent", ylim=(-3, 104))
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def check_labels():
    origin = np.zeros((4, 2))
    target = np.tile([1.0, 0.0], (4, 1))
    predicted = np.array([[0.5, 0], [0.5, 0.2], [-0.5, 0], [0, 0]])
    u, d, _, clock, geometric, optimum = labels(origin, target * 0.5, target, predicted, 0.5)
    np.testing.assert_allclose(geometric, [0.5, 0.5, -0.5, 0])
    np.testing.assert_allclose(optimum, [2, 0.5 / 0.29, -2, np.nan])
    np.testing.assert_allclose(clock, geometric)
    np.testing.assert_allclose(errors(u, d, clipped_scale_from_time(geometric)), [0, .16, 2.25, 1])


def main(args):
    torch.set_num_threads(2)
    start = time.perf_counter()
    check_labels()
    x0 = np.concatenate([np.random.default_rng(seed).standard_normal((N, 2)) for seed in TEST])
    independent = np.concatenate([teacher_target(seed) for seed in TEST])
    radius = np.linalg.norm(x0, axis=1, keepdims=True)
    mapped = x0 / radius * radii(-np.expm1(-radius**2 / 2))[1]
    assert torch.isfinite(torch.from_numpy(mapped)).all()
    rows = []
    weights = []
    for i in range(1, 4):
        path = args.weights_root / f"x1-low-v{i}" / "field.pt"
        model = 112099 + i
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if args.prior is not None:
            prior = json.loads((args.prior / f"seed{model}" / "meta.json").read_text(encoding="utf8"))
            assert digest == prior["sha256"]
        weights.append(dict(seed=model, path=str(path), sha256=digest))
        rows.extend(collect(load_field(path), model, x0, independent, mapped))
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "paired.csv", rows)
    dump(args.out / "summary.csv", summary)
    plot(summary, args.out / "timeprime.png")
    metadata = dict(weights=weights, prior=str(args.prior), sample_seeds=list(TEST), n=N,
                    torch=str(torch.__version__), numpy=np.__version__,
                    device="cpu", threads=torch.get_num_threads(), steps=STEPS,
                    snap_steps=list(SNAPSHOTS), time_range=[MIN_TIME, 1.0], extended_max=2.0,
                    paired_tests=len(TEST), seconds=time.perf_counter() - start,
                    euler_batches_per_weight=STEPS, teacher_batches_per_weight=len(SNAPSHOTS))
    (args.out / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights-root", type=Path, default=Path(".tmp"))
    parser.add_argument("--prior", type=Path)
    main(parser.parse_args())
