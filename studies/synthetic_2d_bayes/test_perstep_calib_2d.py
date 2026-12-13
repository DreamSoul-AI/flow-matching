"""
2D test of PER-STEP x1_hat time calibration (zero extra NFE) vs the earlier END-ONLY refinement.

PerStep_Calib (new, user's idea), at every step k with nominal clock t_k -> t_{k+1}:
  v      = v_theta(x_k, t_k)                      (query time stays NOMINAL)
  x1_hat = x_k + (1 - t_k) * v                    (nominally at t=1, really only at T_hat < 1)
  T_hat  = argmax_t q_phi(T=t | x1_hat)
  lam    = (t_{k+1} - t_k) / (T_hat - t_k)        (Euler uses (t_{k+1}-t_k)/(1-t_k))
  lam    clamped so that lam0 <= lam <= 1
  x_{k+1}= x_k + lam * (x1_hat - x_k)
  last step returns x1_hat.
Exactly K NFE, same as Euler.

Methods (NFE = K for all):
  Euler_Uniform
  EndRefine_qPhi       earlier method: K-2 Euler steps to t=1, then 2 refinement NFEs at predicted T_hat
  PerStep_Calib_qPhi   new method, T_hat predicted by q_phi
  PerStep_Calib_FixedT control: T_hat replaced by constant 0.9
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
METHODS = ["Euler_Uniform", "EndRefine_qPhi", "PerStep_Calib_qPhi", "PerStep_Calib_FixedT09"]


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
    N = len(x0)
    bins = torch.linspace(0.0, 1.0, 101, device=DEVICE)

    def infer(x):
        return bins[torch.argmax(t_head(x), dim=1)].clamp(0.05, 0.99)

    def infer_fixed(x):
        return torch.full((len(x),), 0.9, device=DEVICE)

    def euler(K):
        x = x0.clone()
        ts = torch.linspace(0, 1, K + 1, device=DEVICE)
        for k in range(K):
            x = x + (ts[k + 1] - ts[k]) * v_net(x, ts[k].expand(N))
        return x

    def end_refine(K, n_refine=2):
        x = euler(K - n_refine)
        for r in range(n_refine):
            t_hat = infer(x)
            v = v_net(x, t_hat)
            frac = 0.65 if r < n_refine - 1 else 1.0
            x = x + (frac * (1.0 - t_hat))[:, None] * v
        return x

    def per_step(K, infer_fn):
        x = x0.clone()
        ts = torch.linspace(0, 1, K + 1, device=DEVICE)
        lam_ratio = []
        for k in range(K):
            tk, tn = float(ts[k]), float(ts[k + 1])
            v = v_net(x, ts[k].expand(N))
            x1h = x + (1.0 - tk) * v
            if k == K - 1:
                x = x1h
                break
            t_hat = infer_fn(x1h)
            denom = (t_hat - tk).clamp(min=tn - tk, max=1.0 - tk)
            lam = ((tn - tk) / denom)[:, None]
            lam_ratio.append(float((lam.mean() / ((tn - tk) / (1.0 - tk))).item()))
            x = x + lam * (x1h - x)
        per_step.last_ratio = lam_ratio
        return x

    out = {}
    for K in KS:
        fns = {
            "Euler_Uniform": lambda: euler(K),
            "EndRefine_qPhi": lambda: end_refine(K),
            "PerStep_Calib_qPhi": lambda: per_step(K, infer),
            "PerStep_Calib_FixedT09": lambda: per_step(K, infer_fixed),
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
            base = [r[(K, "Euler_Uniform")][0] for r in runs]
            for m in METHODS:
                mm = torch.tensor([r[(K, m)][0] for r in runs])
                nn_ = torch.tensor([r[(K, m)][1] for r in runs])
                wins = sum(1 for a, b in zip(mm.tolist(), base) if a < b)
                tag = "" if m == "Euler_Uniform" else f"  wins_vs_Euler(MMD)={wins}/{len(SEEDS)}"
                print(f"   {m:24s} MMD2={mm.mean():6.2f}+-{mm.std():5.2f} | NLL={nn_.mean():6.3f}+-{nn_.std():5.3f}{tag}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
