"""CPU supervised clocks on exactly labelled independent linear interpolants."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from benchmark_fields import FIELDS
from probe_exact_time_posterior_2d import AmortizedTimePosterior, sample_ring, sample_two_rings
from verify_x1_time_refine_2d import sample_8_gaussians


def real(name, n):
    if name == "ring":
        return sample_ring(n, device="cpu")
    if name == "two_rings":
        return sample_two_rings(n, device="cpu")
    if name == "eight_modes":
        return sample_8_gaussians(n, device="cpu")
    noise = torch.randn(n, 2)
    if name == "ellipse":
        return noise * torch.tensor([1.6, .35])
    if name == "unequal_pair":
        return torch.tensor([[-1.6, -.6], [1.2, .8]])[(torch.rand(n) >= .75).long()] + .28*noise
    if name == "grid9":
        return 1.6*torch.randint(-1, 2, (n, 2)) + .18*noise
    raise ValueError(name)


def examples(name, n):
    start = torch.randn(n, 2)
    label = torch.randint(101, (n,))
    t = label[:, None]/100
    x = (1-t)*start + t*real(name, n)
    return (x, torch.cat((start, x), dim=1)), label


def heads():
    first, second = AmortizedTimePosterior(), AmortizedTimePosterior()
    second.net[0] = nn.Linear(4, 128)
    return nn.ModuleList([first, second])


def train(name, seed, steps, out):
    start = time.perf_counter()
    torch.manual_seed(seed)
    models = heads()
    optimizer = torch.optim.AdamW(models.parameters(), lr=.002, weight_decay=1e-4)
    for _ in range(steps):
        features, labels = examples(name, 512)
        optimizer.zero_grad(set_to_none=True)
        loss = sum(nn.functional.cross_entropy(net(x), labels) for net, x in zip(models, features))
        loss.backward()
        optimizer.step()
    models.eval()
    torch.save(models.state_dict(), out/(name+".pt"))
    torch.manual_seed(seed+10000)
    with torch.inference_mode():
        features, labels = examples(name, 8192)
        report = {}
        for key, net, x in zip(["state", "anchor"], models, features):
            logits = net(x)
            mean = logits.softmax(1) @ torch.arange(101, dtype=logits.dtype)
            report[key] = dict(cross_entropy=nn.functional.cross_entropy(logits, labels).item(),
                               map_mae=(logits.argmax(1)-labels).abs().float().mean().item()/100,
                               mean_mae=(mean-labels).abs().mean().item()/100)
    report.update(seconds=time.perf_counter()-start, seed=seed, steps=steps, batch=512,
                  torch=str(torch.__version__), device=str(next(models.parameters()).device))
    (out/(name+".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(name, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=2100)
    args = p.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    for i, name in enumerate(FIELDS):
        train(name, args.seed+i, args.steps, args.output)
