"""Train lightweight query/next-action classifiers on training-only schedule trials."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from train_clock_heads import nn, torch
from benchmark_fields import FIELDS, RADIAL, field_for, inputs, reference
from ring_residual import K, GRID, WIDTH

N = 128
TRAIN = (3100, 3101, 3102, 3103)
U = np.arange(K+1)/K
WARP = .125*U*(1-U)
BASE = np.r_[0., GRID]


def batch(name, seeds):
    x = inputs(name, seeds, N)
    if name not in RADIAL:
        return x
    angles = np.concatenate([np.random.default_rng(s+50000).uniform(0, 2*np.pi, N) for s in seeds])
    return x*np.column_stack([np.cos(angles), np.sin(angles)])


def norm(x):
    return np.linalg.norm(x, axis=1, keepdims=True)


def flow(name):
    f = field_for(name)
    if name not in RADIAL:
        return f

    def radial(x, t):
        r = norm(x)
        return x/np.maximum(r, 1e-14)*f(r, t)
    return radial


def endpoint(name, x):
    if name not in RADIAL:
        return reference(name, x)
    r = norm(x)
    target, gap = reference(name, r)
    return x*target/r, gap


def actions(i, t, b):
    # For constant b, follow the selected warped grid exactly. For changing b,
    # allocate its remaining-time fraction and enforce a bounded step.
    if i == K-1:
        return np.ones_like(t)
    start = BASE[i] + b*WARP[i]
    end = BASE[i+1] + b*WARP[i+1]
    fraction = (end-start)/(1-start)
    lo = np.maximum(t+.75*WIDTH[i], 1-1.25*(1-GRID[i]))
    hi = np.minimum(t+1.25*WIDTH[i], 1-.75*(1-GRID[i]))
    return np.clip(t+(1-t)*fraction, lo, hi)


def feature(x0, x, zprev, t, i, v=None):
    # Explicit radii plus raw vectors. Query head never receives the current velocity.
    pieces = [x0, norm(x0), t[:, None], np.full((len(t), 1), i/K),
              x, norm(x), zprev, norm(zprev)]
    if v is not None:
        pieces += [v, norm(v)]
    return np.column_stack(pieces).astype("float32")


def classifier(dim):
    return nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3))


def models():
    return nn.ModuleList([classifier(11), classifier(14), classifier(5), classifier(5)])


def examples(name):
    x0 = batch(name, TRAIN)
    ref, gap = endpoint(name, x0)
    field = flow(name)
    trials = []
    # Put the unchanged baseline first for exact ties.
    menu = [(a, b) for a in (0, -1, 1) for b in (0, -1, 1)]
    for a, b in menu:
        x = z = x0
        for i in range(K):
            t = np.full(len(x), BASE[i]+b*WARP[i])
            q = t + .0005 + .0004*a
            v = field(x, q)
            if a == b == 0:
                if i == 0:
                    rows = []
                rows.append(feature(x0, x, z, t, i, v))
                z = x+(1-q[:, None])*v
            x = x+(BASE[i+1]+b*WARP[i+1]-t[:, None])*v
        trials.append(norm(x-ref)[:, 0])
    losses = np.column_stack(trials)
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite training endpoint")
    labels = np.array(menu)[losses.argmin(1)] + 1
    return torch.from_numpy(np.stack(rows)), torch.from_numpy(labels).long(), gap


def train(name, out, seed):
    start = time.perf_counter()
    feats, y, gap = examples(name)
    torch.manual_seed(seed)
    nets = models()
    opt = torch.optim.AdamW(nets.parameters(), lr=.002, weight_decay=1e-4)
    for it in range(800):
        j = torch.randint(len(y), (256,))
        state = feats[torch.randint(K, (256,)), j]
        parts = (state[:, :11], state, state[:, :5], state[:, :5])
        losses = [nn.functional.cross_entropy(net(p), y[j, k%2]) for k, (net, p) in enumerate(zip(nets, parts))]
        if it == 0:
            first = [x.item() for x in losses]
        opt.zero_grad(set_to_none=True)
        sum(losses).backward()
        opt.step()
    torch.save(nets.state_dict(), out/(name+"_decision.pt"))
    info = dict(seed=seed, train_seeds=TRAIN, steps=800, batch=256, labels=len(y),
                query_counts=torch.bincount(y[:, 0], minlength=3).tolist(),
                next_counts=torch.bincount(y[:, 1], minlength=3).tolist(),
                first_loss=first, last_loss=[x.item() for x in losses],
                reference_gap=gap, seconds=time.perf_counter()-start)
    (out/(name+"_decision.json")).write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf8")
    print(name, info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    for i, name in enumerate(FIELDS):
        train(name, args.output, 4100+i)
