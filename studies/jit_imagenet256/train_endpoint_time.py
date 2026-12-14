"""Train ImageNet Predict-T on labelled mixtures, then read the frozen JiT traces."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch import nn
import numpy as np

from read_endpoint_times import features, known_mixes, plot


IMAGE_START = 2048
FIT, VALID, TEST = 3072, 512, 512
NOISE_SEED = 169312
SEEDS = (169320, 169321, 169322)


class PredictTime(nn.Module):
    def __init__(self, center, scale, residual):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.residual = residual
        self.body = nn.Sequential(nn.Linear(center.numel(), 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1))
        if residual:
            nn.init.zeros_(self.body[-1].weight)
            nn.init.zeros_(self.body[-1].bias)

    def forward(self, inputs):
        value = self.body((inputs - self.center) / self.scale).squeeze(-1)
        return inputs[:, 0] + .01 * value if self.residual else value


def train(inputs, targets, seed, residual):
    torch.manual_seed(seed)
    train_x, valid_x = inputs[:FIT], inputs[FIT:FIT + VALID]
    train_t, valid_t = targets[:FIT], targets[FIT:FIT + VALID]
    model = PredictTime(train_x.mean(0), train_x.std(0), residual)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    best = float("inf")
    for step in range(1, 1501):
        idx = torch.randint(FIT, (256,))
        optimizer.zero_grad(set_to_none=True)
        ((model(train_x[idx]) - train_t[idx]).square().mean()).backward()
        optimizer.step()
        if step % 100 == 0:
            with torch.no_grad():
                error = float((model(valid_x).clamp(0, 1) - valid_t).abs().mean())
            if error < best:
                best = error
                saved = {name: value.detach().clone() for name, value in model.state_dict().items()}
                selected = step
    model.load_state_dict(saved)
    return model.eval(), best, selected


@torch.inference_mode()
def test(model, x, t):
    predictions = x[:, 0] if model is None else model(x)
    errors = (predictions.clamp(0, 1) - t).abs()
    close = t >= .98
    return dict(n=len(t), n_near_1=int(close.sum()), mae=float(errors.mean()),
                p90=float(errors.quantile(.9)), near_1_mae=float(errors[close].mean()))


@torch.inference_mode()
def inspect(preview, models):
    manifest = json.loads((preview / "meta.json").read_text(encoding="utf8"))
    noise = torch.from_numpy(np.load(preview / "initial.npy"))
    rows, charts = [], {}
    for cfg in (1, 3):
        outputs = np.load(preview / f"endpoint_cfg{cfg}.npy", mmap_mode="r")
        signals = [features(torch.from_numpy(step.copy()), noise) for step in outputs]
        for method, seed, model in models:
            scores = torch.stack([model(x).clamp(0, 1) for x in signals]).numpy()
            if method == "direct" and seed == SEEDS[0]:
                charts[cfg] = scores
            for i, readings in enumerate(scores):
                rows.extend(dict(method=method, seed=seed, cfg=cfg, call=i + 1, query=manifest["queries"][i],
                                 class_id=label[0], tprime=float(score))
                            for label, score in zip(manifest["classes"], readings))
    return rows, charts, manifest


def dump(path, rows):
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    torch.set_num_threads(2)
    x, t = known_mixes(args.reference, start=IMAGE_START, count=FIT + VALID + TEST, seed=NOISE_SEED)
    x, t = torch.from_numpy(x).float(), torch.from_numpy(t).float()
    test_x, test_t = x[-TEST:], t[-TEST:]
    args.out.mkdir(parents=True, exist_ok=False)
    models = []
    summary = [dict(method="projection", seed="", **test(None, test_x, test_t))]
    for method in ("direct", "residual"):
        for seed in SEEDS:
            model, valid_mae, step = train(x, t, seed, residual=method == "residual")
            torch.save(model.state_dict(), args.out / f"{method}-{seed}.pt")
            models.append((method, seed, model))
            row = dict(method=method, seed=seed, selected_step=step, validation_mae=valid_mae, **test(model, test_x, test_t))
            summary.append(row)
            print(row, flush=True)
    rows, charts, manifest = inspect(args.preview, models)
    dump(args.out / "neural_mix_validation.csv", summary)
    dump(args.out / "neural_tprime_by_call.csv", rows)
    plot(args.out / "jit_neural_tprime.png", charts, manifest["classes"], manifest["queries"])
    meta = dict(reference=str(args.reference), image_start=IMAGE_START, partitions=[FIT, VALID, TEST],
                noise_seed=NOISE_SEED, seeds=SEEDS, size=[48, 48], updates=1500, batch=256,
                weights_frozen=manifest["weight_sha256"], preview=str(args.preview), torch=torch.__version__,
                numpy=np.__version__, chart_seed=SEEDS[0], chart_method="direct")
    (args.out / "neural_time_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(".shared/data/ImageNet/ADM/VIRTUAL_imagenet256_labeled.npz"))
    run(parser.parse_args())
