"""Compare inferred progress with local displacement on identical Euler states."""
import argparse
import json
from pathlib import Path

import torch

from probe_exact_time_posterior_2d import (
    DEVICE, compute_mmd2_rbf, sample_ring, sample_two_rings, train_fm_and_time_head,
)
from verify_x1_time_refine_2d import sample_8_gaussians


def reference(net, x, t, dt, subdivisions):
    h = dt / subdivisions
    for i in range(subdivisions):
        s = t + i * h
        v = net(x, s)
        x = x + h * net(x + h * v / 2, s + h / 2)
    return x


@torch.no_grad()
def evaluate(net, head, sample, seed, k, n=2000):
    torch.manual_seed(1000 + seed)
    data = sample(n, device=DEVICE)
    x = torch.randn_like(data)
    bins = torch.linspace(0, 1, 101, device=DEVICE)
    dt = 1 / k
    steps = []
    for i in range(k - 1):
        t = x.new_full((n,), i / k)
        delta = dt * net(x, t)
        endpoint = x + (k - i) * delta
        pred = bins[head(endpoint).argmax(1)].clamp(0.05, 0.99)
        gain = (1 - t) / (pred - t).clamp_min(dt)
        coarse = reference(net, x, t, dt, 64)
        target = reference(net, x, t, dt, 128)
        best = ((target - x) * delta).sum(1) / delta.square().sum(1).clamp_min(1e-20)
        best = best.clamp(1, k - i)

        def error(scale):
            return (x + scale[:, None] * delta - target).square().sum(1).mean().item()

        steps.append(dict(step=i, saturation=(pred <= t + dt).float().mean().item(),
                          mean_gain=gain.mean().item(), best_gain=best.mean().item(),
                          ref_gap=(target - coarse).square().sum(1).mean().item(),
                          euler=error(torch.ones_like(gain)), predicted=error(gain),
                          shuffled=error(gain.roll(1)), static=error(gain.mean().expand_as(gain)),
                          oracle=error(best)))
        x = x + delta
    x = x + dt * net(x, x.new_full((n,), 1 - dt))
    return dict(seed=seed, k=k, n=n, steps=steps, euler_mmd2_x1e3=compute_mmd2_rbf(x, data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--datasets", nargs="+", choices=["ring", "two", "eight"], default=["ring"])
    args = parser.parse_args()
    samples = dict(ring=sample_ring, two=sample_two_rings, eight=sample_8_gaussians)
    with args.output.open("x", encoding="utf-8") as out:
        for name in args.datasets:
            for seed in args.seeds:
                fn = samples[name]
                net, head = train_fm_and_time_head(fn, steps=4500, seed=seed)
                for k in (6, 8, 12):
                    result = evaluate(net.eval(), head.eval(), fn, seed, k)
                    print(json.dumps(dict(dataset=name, device=str(DEVICE), torch=str(torch.__version__),
                                          **result), allow_nan=False), file=out, flush=True)
