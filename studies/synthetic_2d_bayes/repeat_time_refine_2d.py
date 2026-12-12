"""
Multi-seed repeat of 2D end-of-sampling TimeRefine (Ring, Two-Rings, 8-Gaussians), equal NFE K in {6, 8, 12}.
Each seed retrains BOTH the velocity net v_theta and the time head q_phi from scratch.

Methods:
  Euler_Uniform           baseline
  AB2_Uniform             2nd-order baseline
  Euler_Refine_qPhi       K-2 Euler steps to t=1, then 2 refinement NFEs at t_hat = argmax q_phi(T|x)
  Euler_Refine_FixedT09   same procedure but t_hat is a CONSTANT 0.9 (control: is predicting T what helps?)
  AB2_Refine_qPhi         K-2 AB2 steps to t=1, then 2 refinement NFEs at predicted t_hat
"""

import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from probe_exact_time_posterior_2d import (  # noqa: E402
    DEVICE, sample_ring, sample_two_rings, compute_mmd2_rbf, compute_exact_nll, train_fm_and_time_head,
)
from verify_x1_time_refine_2d import sample_8_gaussians  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
KS = [6, 8, 12]
METHODS = ["Euler_Uniform", "AB2_Uniform", "Euler_Refine_qPhi", "Euler_Refine_FixedT09", "AB2_Refine_qPhi"]


def run_one(sample_fn, seed):
    v_net, t_head = train_fm_and_time_head(sample_fn, steps=4500, seed=seed)
    return _eval_one(sample_fn, seed, v_net, t_head)


@torch.no_grad()
def _eval_one(sample_fn, seed, v_net, t_head):
    v_net.eval()
    t_head.eval()
    torch.manual_seed(1000 + seed)
    data_ref = sample_fn(2000, device=DEVICE)
    x0 = torch.randn(2000, 2, device=DEVICE)
    bins = torch.linspace(0.0, 1.0, 101, device=DEVICE)

    def infer(x):
        return bins[torch.argmax(t_head(x), dim=1)].clamp(0.05, 0.99)

    def infer_fixed(x):
        return torch.full((len(x),), 0.9, device=DEVICE)

    def euler(K):
        x = x0.clone()
        ts = torch.linspace(0, 1, K + 1, device=DEVICE)
        for k in range(K):
            x = x + (ts[k + 1] - ts[k]) * v_net(x, ts[k].expand(len(x)))
        return x

    def ab2(K):
        x = x0.clone()
        ts = torch.linspace(0, 1, K + 1, device=DEVICE)
        pv, ph = None, None
        for k in range(K):
            h = float(ts[k + 1] - ts[k])
            v = v_net(x, ts[k].expand(len(x)))
            x = x + h * v if pv is None else x + h * (v + min(h / (2 * ph), 1.5) * (v - pv))
            pv, ph = v, h
        return x

    def refine(K, base, infer_fn, n_refine=2):
        x = base(K - n_refine)
        for r in range(n_refine):
            t_hat = infer_fn(x)
            v = v_net(x, t_hat)
            frac = 0.65 if r < n_refine - 1 else 1.0
            x = x + (frac * (1.0 - t_hat))[:, None] * v
        return x

    out = {}
    for K in KS:
        fns = {
            "Euler_Uniform": lambda: euler(K),
            "AB2_Uniform": lambda: ab2(K),
            "Euler_Refine_qPhi": lambda: refine(K, euler, infer),
            "Euler_Refine_FixedT09": lambda: refine(K, euler, infer_fixed),
            "AB2_Refine_qPhi": lambda: refine(K, ab2, infer),
        }
        for m, fn in fns.items():
            xg = fn()
            out[(K, m)] = (compute_mmd2_rbf(xg, data_ref), compute_exact_nll(xg, data_ref))
    return out


def main():
    t0 = time.time()
    for name, fn in [("Ring", sample_ring), ("Two-Rings", sample_two_rings), ("8-Gaussians", sample_8_gaussians)]:
        runs = [run_one(fn, s) for s in SEEDS]
        print(f"\n===== {name}  ({len(SEEDS)} seeds, mean +- std of MMD2 x1e3 | NLL) =====")
        for K in KS:
            print(f"  --- NFE = {K} ---")
            base_mmd = [r[(K, "Euler_Uniform")][0] for r in runs]
            for m in METHODS:
                mm = torch.tensor([r[(K, m)][0] for r in runs])
                nn_ = torch.tensor([r[(K, m)][1] for r in runs])
                wins = sum(1 for a, b in zip(mm.tolist(), base_mmd) if a < b)
                tag = "" if m == "Euler_Uniform" else f"  wins_vs_Euler(MMD)={wins}/{len(SEEDS)}"
                print(f"   {m:24s} MMD2={mm.mean():6.2f}+-{mm.std():5.2f} | NLL={nn_.mean():6.3f}+-{nn_.std():5.3f}{tag}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
