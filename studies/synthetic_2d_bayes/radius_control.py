"""Supplementary radius-only control and repeat fits on unchanged action labels."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from learn_decisions import (FIELDS, K, N, actions, batch, classifier, endpoint, examples,
                             flow, models, nn, norm, torch)
from test_trained_clocks import TEST, action, rmse, run


@torch.inference_mode()
def radius_only(field, x0, nets):
    r0 = norm(x0)
    x, t = x0, np.zeros(len(x0))
    for i in range(K):
        # Both decisions depend exclusively on the initial radius and step index.
        f = np.column_stack((r0, np.full(len(t), i/K))).astype("float32")
        q = t + .0005 + .0004*action(nets[0], f)
        nxt = actions(i, t, action(nets[1], f))
        if np.any(nxt <= t) or np.any(q >= 1) or np.any(q < 0):
            raise ValueError("Invalid grid")
        x = x+(nxt-t)[:, None]*field(x, q)
        t = nxt
    np.testing.assert_array_equal(t, np.ones_like(t))
    return x


def repeat(name, idx, output):
    start = time.perf_counter()
    feats, labels, _ = examples(name)
    field = flow(name)
    x = batch(name, TEST)
    target, _ = endpoint(name, x)
    rows = []
    for seed in (6100+idx, 6200+idx, 6300+idx):
        torch.manual_seed(seed)
        nets = models()
        radius = nn.ModuleList([classifier(2), classifier(2)])
        all_nets = nn.ModuleList([*nets, *radius])
        opt = torch.optim.AdamW(all_nets.parameters(), lr=.002, weight_decay=1e-4)
        for _ in range(800):
            j = torch.randint(len(labels), (256,))
            state = feats[torch.randint(K, (256,)), j]
            r = state[:, [2, 4]]
            parts = (state[:, :11], state, state[:, :5], state[:, :5], r, r)
            loss = sum(nn.functional.cross_entropy(net(p), labels[j, k%2])
                       for k, (net,p) in enumerate(zip(all_nets, parts)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        all_nets.eval()
        torch.save(all_nets.state_dict(), output/f"{name}-{seed}.pt")
        for key in ("radius_only", "start_only", "learn_both"):
            pred = radius_only(field, x, radius) if key == "radius_only" else run(field, x, key, nets=nets)
            for i, test in enumerate((*TEST, "all")):
                s = slice(None) if test == "all" else slice(i*N,(i+1)*N)
                rows.append(dict(field=name, train_seed=seed, test_seed=test, method=key,
                                 endpoint_rmse=rmse(pred[s], target[s]), nfe=K))
    with (output/(name+".csv")).open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(name, time.perf_counter()-start, [r["endpoint_rmse"] for r in rows if r["test_seed"]=="all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    start = time.perf_counter()
    for i, name in enumerate(FIELDS):
        repeat(name, i, args.output)
    (args.output/"elapsed.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start)))
