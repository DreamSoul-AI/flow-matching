"""Audit saved Euler query paths and their endpoint tails on CPU."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from gradient_query_oracle import dump, inputs, interpolate, kernel, load_field, rollout, score, torch


def check_gradient(model):
    r, d, y = inputs(126100)
    r = r[:12].double()
    d, y = torch.tensor(d[:12]), torch.tensor(y[:12])

    def loss(q):
        x = rollout(model, r, torch.cat([torch.zeros_like(q[:1]), q])) * d
        return kernel(x, x) - 2 * kernel(x, y)

    q = torch.tensor([.7, .32, .85], dtype=torch.double)[:, None, None].repeat(1, 12, 1)
    assert torch.autograd.gradcheck(loss, (q.requires_grad_(),), fast_mode=True)


def audit(weights, folder):
    torch.set_num_threads(2)
    model = load_field(weights)
    paths = np.load(folder / "queries.npz")
    rows = []
    with (folder / "paired.csv").open() as stream:
        for row in csv.DictReader(stream):
            seed, b, method = int(row["seed"]), int(row["budget"]), row["method"]
            r, d, ref = inputs(seed)
            times = torch.tensor(paths[f"{seed}_{b}_{method}"])[:, :, None]
            assert len(times) == b and (times[0] == 0).all() and times.min() >= 0 and times.max() < 1
            hits = []
            hook = model.body.register_forward_hook(lambda m, args, out: hits.append(len(out)))
            try:
                x = rollout(model, r, times)
            finally:
                hook.remove()
            assert hits == [len(r)] * b
            np.testing.assert_allclose(score(x, d, ref)[1], float(row["test_v"]), atol=1e-6)
            w = r
            for j, t in enumerate(times):
                end = model(w, t)
                s = times[j+1] if j+1 < b else torch.ones_like(t)
                step = interpolate(w, end, t, s)
                torch.testing.assert_close(step, w+(s-t)/(1-t)*(end-w), atol=1e-4, rtol=1e-5)
                w = step
            torch.testing.assert_close(w, x)
            rows.append(dict(**row, max_radius=x.abs().max().item(),
                             outside_5sigma=int(((x.abs()-2).abs() > .4).sum()),
                             min_step_ratio=((times[1:]-times[:-1])/(1-times[:-1])).min().item()))
    check_gradient(model.double())
    dump(folder / "audit.csv", rows)
    for b in ("4", "8"):
        def col(method, name):
            return np.array([float(a[name]) for a in rows if a["budget"] == b and a["method"] == method])
        for method in ("mono", "free", "sorted_free"):
            v = col(method, "test_v")
            diff = v - col("mono", "test_v")
            half = student.ppf(.975, len(v)-1)*diff.std(ddof=1)/np.sqrt(len(v))
            print(b, method, np.round([v.mean(), diff.mean(), half, col(method,"reverse").mean(),
                  col(method,"max_radius").max(), col(method,"outside_5sigma").sum(),
                  col(method,"min_step_ratio").min(), (diff<0).sum()], 5))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
