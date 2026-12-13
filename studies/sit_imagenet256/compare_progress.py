"""Matched 250-step SiT pilot. Diagnostics never feed reference solves into sampling."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from sample_imagenet import MODELS, ROOT, LatentTimePosteriorHead, load_sd_vae_decoder
from sit_models import SiT

K = 250
METHODS = ("euler", "geometry", "per_step", "sde_sigma")
PROBES = (0, 25, 62, 125, 187, 225, 248)


def dot(a, b):
    return (a * b).flatten(1).sum(1)


def geometry(x0, x, v, t, h):
    direction = x + (1 - t) * v - x0
    norm = dot(direction, direction)
    tau = torch.where(norm > 1e-12, dot(x - x0, direction) / norm.clamp_min(1e-12), t)
    delta = tau - t
    correction = (-delta).clamp(-h / 2, h / 2)
    return delta, correction


def velocity(net, x, t, y):
    labels = torch.cat((y, torch.full_like(y, 1000)))
    ts = x.new_full((len(labels),), t)
    cond, null = net(torch.cat((x, x)).bfloat16(), ts, labels).float().chunk(2)
    guided = cond.clone()
    guided[:, :3] = null[:, :3] + 1.5 * (cond[:, :3] - null[:, :3])
    return guided


def sample(net, head, x0, y, method, generator):
    x = x0.clone()
    stats, probes = [], []
    for i in range(K):
        if method == "sde_sigma":
            t = i * 0.96 / (K - 1)
            h = 0.96 / (K - 1) if i < K - 1 else 0.04
            v = velocity(net, x, t, y)
            x = x + h * ((1 + t) * v - x)
            if i < K - 1:
                noise = torch.randn(x.shape, generator=generator, device=x.device)
                x = x + math.sqrt(2 * h * (1 - t)) * noise
            continue
        t, h = i / K, 1 / K
        v = velocity(net, x, t, y)
        delta, change = geometry(x0, x, v, t, h)
        if method == "euler" and i in PROBES:
            probes.append((i, x, v, delta, change))
        if method == "per_step" and i < K - 1:
            pred = (head(x + (1 - t) * v).argmax(1).float() / 100).clamp(.05, .99)
            change = h * ((1 - t) / (pred - t).clamp_min(h) - 1)
        elif method != "geometry" or i == K - 1:
            change = torch.zeros_like(delta)
        stats.append(torch.stack((delta, change), dim=1))
        x = x + (h + change)[:, None, None, None] * v
    return x, torch.stack(stats) if stats else None, probes


def local_check(net, y, probes):
    rows = []
    for i, x, v, delta, change in probes:
        t, h = i / K, 1 / K
        mid = velocity(net, x + h / 2 * v, t + h / 2, y)
        # Two half midpoint steps give an independent refinement check.
        half = x + h / 2 * velocity(net, x + h / 4 * v, t + h / 4, y)
        vh = velocity(net, half, t + h / 2, y)
        target = half + h / 2 * velocity(net, half + h / 4 * vh, t + 3 * h / 4, y)
        err = target - (x + h * v)
        best = dot(err, v) / dot(v, v).clamp_min(1e-12)
        residual = err - change[:, None, None, None] * v
        gap = target - (x + h * mid)
        rows.append(torch.stack((delta, change, best, dot(err, err), dot(residual, residual),
                                 dot(gap, gap)), dim=1))
    return torch.stack(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=32, choices=range(2, 1001), metavar="2..1000")
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.device("meta"):
        net = SiT()
    sd = torch.load(MODELS / "SiT-XL-2-256/SiT-XL-2-256.pt", map_location="cpu",
                    weights_only=True, mmap=True)
    net.load_state_dict(sd.get("ema", sd), strict=True, assign=True)
    net.to(device="cuda", dtype=torch.bfloat16).eval()
    del sd
    vae = load_sd_vae_decoder(MODELS / "sd-vae-ft-ema/diffusion_pytorch_model.safetensors",
                              device="cuda", dtype=torch.float16)
    head = LatentTimePosteriorHead(n_bins=101)
    head.load_state_dict(torch.load(ROOT / ".tmp/sit_time_posterior_head/q_phi_sit_latent.pt",
                                    map_location="cpu", weights_only=True))
    head.cuda().eval()
    rng = torch.Generator().manual_seed(args.seed)
    noise = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    labels = torch.randperm(1000, generator=rng)[:args.n]
    init = torch.randn(args.n, 4, 32, 32, generator=rng)
    timing = {}
    for method in METHODS:
        start = time.monotonic()
        rgb, stats, checks = [], [], []
        for j in range(0, args.n, 16):
            x0, y = init[j:j+16].cuda(), labels[j:j+16].cuda()
            z, trace, probes = sample(net, head, x0, y, method, noise)
            if trace is not None:
                stats.append(trace.cpu().numpy())
            if probes:
                checks.append(local_check(net, y, probes).cpu().numpy())
            imgs = vae.decode(z)
            if not torch.isfinite(imgs).all():
                raise ValueError(method)
            rgb.append((imgs * 127.5 + 128).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
            print(method, j + len(y), flush=True)
        np.save(args.output / (method + ".npy"), np.concatenate(rgb))
        for suffix, values in (("_trace", stats), ("_local", checks)):
            if values:
                data = np.concatenate(values, axis=1)
                if not np.isfinite(data).all():
                    raise ValueError(method + suffix)
                np.save(args.output / (method + suffix + ".npy"), data)
        timing[method] = time.monotonic() - start
    meta = dict(n=args.n, k=K, cfg=1.5, cfg_channels=3, seed=args.seed, labels=labels.tolist(),
                methods=METHODS, seconds_including_probes=timing, probes=PROBES,
                trace=["tau_minus_t", "step_adjustment"],
                local=["tau_minus_t", "step_adjustment", "optimal_adjustment",
                       "euler_sq", "geometry_sq", "midpoint_gap_sq"],
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    (args.output / "complete.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
