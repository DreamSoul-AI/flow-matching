"""Held-out paired evaluation of time prediction versus action supervision."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from learn_decisions import (BASE, FIELDS, K, N, TRAIN, actions, batch, endpoint,
                             feature, flow, models, torch)
from train_clock_heads import heads
from benchmark_residual import rmse

TEST = tuple(range(5100, 5108))
ARMS = ("fixed", "state_map", "anchor_map", "anchor_bounded", "learn_q", "learn_next",
        "learn_both", "start_only", "static_menu")


def action(net, features):
    probs = net(torch.from_numpy(features)).softmax(1)
    return (probs[:, 2]-probs[:, 0]).double().numpy()


@torch.inference_mode()
def run(field, x0, mode, clocks=None, nets=None, static=(0, 0)):
    z = x = x0
    t = np.zeros(len(x))
    nfe = 0
    for i in range(K):
        q = t + .0005
        b = 0.
        if mode in ("state_map", "anchor_map", "anchor_bounded"):
            raw = x if mode == "state_map" else np.column_stack((x0, x))
            net = clocks[0 if mode == "state_map" else 1]
            pred = net(torch.from_numpy(raw).float()).argmax(1).numpy()/100
            if mode == "anchor_bounded":
                q = q + np.clip(pred-t, -.0004, .0004)
            else:
                q = np.clip(pred, .01, .99) if i else np.zeros_like(t)
        elif mode in ("learn_q", "learn_both", "start_only"):
            features = feature(x0, x, z, t, i)
            a = action(nets[2], features[:, :5]) if mode == "start_only" else action(nets[0], features)
            q = q + .0004*a
        elif mode == "static_menu":
            q = q + .0004*static[0]
            b = static[1]
        if np.any((q<0) | (q>=1)):
            raise ValueError("Invalid query")
        v = field(x, q)
        nfe += 1
        if mode in ("learn_next", "learn_both"):
            b = action(nets[1], feature(x0, x, z, t, i, v))
        elif mode == "start_only":
            b = action(nets[3], features[:, :5])
        z = x + (1-q[:, None])*v
        nxt = actions(i, t, b) if mode in ("learn_next","learn_both","start_only","static_menu") else np.full_like(t, BASE[i+1])
        if not np.all(nxt > t):
            raise ValueError("Non-increasing")
        x = x+(nxt-t)[:, None]*v
        t = nxt
    if nfe != 250 or not np.isfinite(x).all() or not np.all(t == 1):
        raise ValueError("Invalid trajectory")
    return x


def projected_rmse(x, y):
    theta = np.pi*np.arange(32)/32
    axes = np.stack([np.cos(theta), np.sin(theta)])
    return float(np.sqrt(np.mean((np.sort(x @ axes, axis=0)-np.sort(y @ axes, axis=0))**2)))


def evaluate(name, args):
    start = time.perf_counter()
    clocks, nets = heads(), models()
    meta = {}
    for obj, root, key in [(clocks, args.clock, name), (nets, args.decision, name+"_decision")]:
        path = root/(key+".pt")
        obj.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        obj.eval()
        meta[key] = json.loads((root/(key+".json")).read_text())
        meta[key]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    field = flow(name)
    train = batch(name, TRAIN)
    goal, _ = endpoint(name, train)
    options = [(a,b) for a in (0,-1,1) for b in (0,-1,1)]
    losses = [rmse(run(field, train, "static_menu", static=ab), goal) for ab in options]
    static = options[int(np.argmin(losses))]
    meta["static"] = static
    meta["static_trials"] = list(zip(options, losses))
    x0 = batch(name, TEST)
    estimates = {key:run(field, x0, key, clocks, nets, static) for key in ARMS}
    target, meta["reference_gap"] = endpoint(name, x0)
    rows = []
    for j, seed in enumerate((*TEST, "all")):
        s = slice(j*N, (j+1)*N) if seed != "all" else slice(None)
        base = rmse(estimates["fixed"][s], target[s])
        for key, x in estimates.items():
            score = rmse(x[s], target[s])
            rows.append(dict(field=name, seed=seed, method=key, n=len(x[s]), nfe=K,
                             endpoint_rmse=score, gain_pct=100*(1-score/base),
                             median_distance=float(np.median(np.linalg.norm(x[s]-target[s], axis=1))),
                             projected_rmse=projected_rmse(x[s],target[s])))
    with (args.output/(name+".csv")).open("x", encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta["seconds"] = time.perf_counter()-start
    (args.output/(name+".json")).write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
    print(name, static, {r["method"]:round(r["endpoint_rmse"],7) for r in rows if r["seed"]=="all"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("clock","decision","output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in FIELDS:
        evaluate(name, args)
