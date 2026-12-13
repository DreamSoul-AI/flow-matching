"""
2D Comprehensive Verification (Ring, Two-Rings, 8-Gaussians):
  1. Compare Extrapolated-x1 Time-Inference Refinement (Oracle MAP, Learned q_phi MAP, & Multi-Round Iterative)
     against ALL strong monotonic baselines at STRICT EQUAL NFE = [6, 8, 12]:
       - Euler_Uniform, Euler_TimeShift_s2, Heun_2ndOrder, AB2_Uniform, AB2_TimeShift_s2
  2. Probe whether frozen v_theta(x, t) alone (ZERO extra network!) can infer T_eff(x1_hat) via self-consistency.
  3. Test Blind Unknown-Noise Denoising / Restoration: given corrupted x with UNKNOWN noise level,
     infer T_MAP(x) via q_phi(T | x) and restore x -> clean manifold in 4 NFE!
"""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
import sys
sys.path.insert(0, str(SCRIPT_DIR))

from probe_exact_time_posterior_2d import (
    DEVICE,
    sample_ring,
    sample_two_rings,
    exact_time_posterior,
    compute_mmd2_rbf,
    compute_exact_nll,
    train_fm_and_time_head,
)

OUT_DIR = REPO_ROOT / ".tmp/synthetic_2d_time_posterior_x1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sample_8_gaussians(n: int, radius: float = 2.2, noise: float = 0.08, device=DEVICE) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi, 9, device=device)[:-1]
    centers = torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=-1)
    idx = torch.randint(0, 8, (n,), device=device)
    return centers[idx] + noise * torch.randn(n, 2, device=device)


def make_shift_grid(K: int, shift: float = 1.0, device=DEVICE) -> torch.Tensor:
    u = torch.linspace(0.0, 1.0, K + 1, device=device)
    if shift == 1.0:
        return u
    ts = u / (u + shift * (1.0 - u) + 1e-12)
    ts[0] = 0.0
    ts[-1] = 1.0
    return ts


def run_all_on_dataset(name: str, sample_fn):
    print(f"\n==================================================================")
    print(f" DATASET: {name}")
    print(f"==================================================================")
    v_net, t_head = train_fm_and_time_head(sample_fn, steps=4500)
    return _eval_all_on_dataset(name, sample_fn, v_net, t_head)


@torch.no_grad()
def _eval_all_on_dataset(name: str, sample_fn, v_net, t_head):
    v_net.eval()
    t_head.eval()

    torch.manual_seed(999)
    data_ref = sample_fn(2000, device=DEVICE)
    x0_eval = torch.randn(2000, 2, device=DEVICE)
    t_grid = torch.linspace(0.01, 0.99, 99, device=DEVICE)
    t_bins_101 = torch.linspace(0.0, 1.0, 101, device=DEVICE)

    def infer_t_qphi_map(x: torch.Tensor) -> torch.Tensor:
        logits = t_head(x)
        return t_bins_101[torch.argmax(logits, dim=1)].clamp(0.05, 0.97)

    def infer_t_oracle_map(x: torch.Tensor) -> torch.Tensor:
        return exact_time_posterior(x, data_ref, t_grid)["t_map"].clamp(0.05, 0.97)

    # --- Standard Strong Monotonic Solvers (Strict Equal K NFE) ---
    def sample_euler(K: int, shift: float = 1.0) -> torch.Tensor:
        x = x0_eval.clone()
        ts = make_shift_grid(K, shift)
        for k in range(K):
            v = v_net(x, ts[k].expand(len(x)))
            x = x + (ts[k + 1] - ts[k]) * v
        return x

    def sample_heun(K: int) -> torch.Tensor:
        S = K // 2
        ts = make_shift_grid(S, 1.0)
        x = x0_eval.clone()
        for s in range(S):
            dt = ts[s + 1] - ts[s]
            v0 = v_net(x, ts[s].expand(len(x)))
            x_p = x + dt * v0
            t1 = min(float(ts[s + 1].item()), 0.995)
            v1 = v_net(x_p, torch.full((len(x),), t1, device=DEVICE))
            x = x + 0.5 * dt * (v0 + v1)
        return x

    def sample_ab2(K: int, shift: float = 1.0) -> torch.Tensor:
        ts = make_shift_grid(K, shift)
        x = x0_eval.clone()
        prev_v, prev_h = None, None
        for k in range(K):
            h = float((ts[k + 1] - ts[k]).item())
            v = v_net(x, ts[k].expand(len(x)))
            if prev_v is None:
                x = x + h * v
            else:
                x = x + h * (v + min(h / (2.0 * prev_h), 1.5) * (v - prev_v))
            prev_v, prev_h = v, h
        return x

    # --- Extrapolated-x1 Time-Inference Refinement (Base = Euler OR AB2!) ---
    def sample_x1_refine(K: int, infer_fn, base_solver: str = "euler", n_refine: int = 2, t_split: float = 0.75) -> torch.Tensor:
        """
        Strict equal K NFE:
          - Phase 1 (K - n_refine NFEs): run Euler or AB2 to t_split, extrapolate x1_hat directly on last step!
          - Phase 2 (n_refine NFEs): iteratively infer T_MAP(x) < 1 and flow (x, T_MAP) -> 1!
        """
        K1 = K - n_refine
        ts1 = torch.linspace(0.0, t_split, K1 + 1, device=DEVICE)
        x = x0_eval.clone()
        prev_v, prev_h = None, None
        for k in range(K1):
            t_cur = float(ts1[k].item())
            v = v_net(x, ts1[k].expand(len(x)))
            if k == K1 - 1:
                # Extrapolate directly to t=1 (x1_hat)!
                x = x + (1.0 - t_cur) * v
            else:
                h = float((ts1[k + 1] - ts1[k]).item())
                if base_solver == "ab2" and prev_v is not None:
                    x = x + h * (v + min(h / (2.0 * prev_h), 1.5) * (v - prev_v))
                else:
                    x = x + h * v
                prev_v, prev_h = v, h

        # Phase 2: Iterative Extrapolate -> Infer T_MAP(x) -> Refine!
        for r in range(n_refine):
            t_hat = infer_fn(x)
            v = v_net(x, t_hat)
            # Each refinement step extrapolates directly to t=1 (or partial step then full)
            if r < n_refine - 1:
                x = x + (0.65 * (1.0 - t_hat))[:, None] * v
            else:
                x = x + (1.0 - t_hat)[:, None] * v
        return x

    # --- Probe: Can frozen v_theta(x, t) alone infer T_eff without q_phi? ---
    # Check ||v_theta(x, t)|| and Tweedie Var(x - t*v) across probe grid t in [0.5, 0.95] on extrapolated x1_hat
    x_eul6 = sample_euler(6)
    t_true_map = infer_t_oracle_map(x_eul6)
    probe_ts = torch.linspace(0.50, 0.96, 12, device=DEVICE)
    # Self-consistency criterion: at true t*, x1_hat(t) = x + (1-t)*v(x, t) should have minimal |d(x1_hat)/dt|
    x1_hats = torch.stack([x_eul6 + (1.0 - float(pt.item())) * v_net(x_eul6, pt.expand(len(x_eul6))) for pt in probe_ts], dim=1)  # (N, G, 2)
    dx1 = (x1_hats[:, 1:] - x1_hats[:, :-1]).norm(dim=-1)  # (N, G-1)
    t_selfcons = 0.5 * (probe_ts[torch.argmin(dx1, dim=1)] + probe_ts[torch.argmin(dx1, dim=1) + 1])
    mae_selfcons = float((t_selfcons - t_true_map).abs().mean().item())
    mae_qphi = float((infer_t_qphi_map(x_eul6) - t_true_map).abs().mean().item())
    print(f"  [T_eff Estimator Check on Euler-6 output] Oracle T_MAP={t_true_map.mean().item():.3f} | "
          f"q_phi_MAP={infer_t_qphi_map(x_eul6).mean().item():.3f} (MAE={mae_qphi:.3f}) | "
          f"ZeroTrain_SelfCons={t_selfcons.mean().item():.3f} (MAE={mae_selfcons:.3f})")

    res = {"generation": {}, "blind_restoration": {}}
    for K in [6, 8, 12]:
        print(f"\n--- Generation Benchmark on {name} | STRICT EQUAL NFE = {K} ---")
        res["generation"][str(K)] = {}
        methods = [
            ("Euler_Uniform", lambda: sample_euler(K, 1.0)),
            ("Euler_TimeShift_s2", lambda: sample_euler(K, 2.0)),
            ("Heun_2ndOrder", lambda: sample_heun(K)),
            ("AB2_Uniform", lambda: sample_ab2(K, 1.0)),
            ("AB2_TimeShift_s2", lambda: sample_ab2(K, 2.0)),
            ("Oracle_Euler_x1Refine", lambda: sample_x1_refine(K, infer_t_oracle_map, "euler", n_refine=2)),
            ("qPhiMAP_Euler_x1Refine", lambda: sample_x1_refine(K, infer_t_qphi_map, "euler", n_refine=2)),
            ("Oracle_AB2_x1Refine", lambda: sample_x1_refine(K, infer_t_oracle_map, "ab2", n_refine=2)),
            ("qPhiMAP_AB2_x1Refine", lambda: sample_x1_refine(K, infer_t_qphi_map, "ab2", n_refine=2)),
        ]
        for mname, fn in methods:
            xg = fn()
            mmd2 = compute_mmd2_rbf(xg, data_ref)
            nll = compute_exact_nll(xg, data_ref)
            res["generation"][str(K)][mname] = {"mmd2_x1e3": round(mmd2, 3), "nll": round(nll, 4)}
            print(f"  {mname:24s} | MMD2(x1e3)={mmd2:6.2f} | NLL={nll:6.3f}")

    # --- Part 3: Blind Unknown-Noise Restoration (User's Real-World Denoising Idea!) ---
    print(f"\n--- Blind Unknown-Noise Restoration on {name} (4 NFE, model NOT told noise level!) ---")
    for true_t in [0.55, 0.70, 0.85]:
        torch.manual_seed(int(true_t * 10000))
        x_clean = sample_fn(2000, device=DEVICE)
        x_noisy = (1.0 - true_t) * torch.randn_like(x_clean) + true_t * x_clean

        # Baseline 0: raw noisy input
        mmd_raw = compute_mmd2_rbf(x_noisy, data_ref)
        nll_raw = compute_exact_nll(x_noisy, data_ref)

        # Baseline 1: fixed blind guess t_fixed = 0.70 -> 1.0 in 4 Euler steps
        def restore_from_t(x_in: torch.Tensor, t_start: torch.Tensor, steps: int = 4) -> torch.Tensor:
            x = x_in.clone()
            t_cur = t_start.clone()
            for s in range(steps):
                dt = (1.0 - t_cur) / float(steps - s)
                v = v_net(x, t_cur)
                x = x + dt[:, None] * v
                t_cur = t_cur + dt
            return x

        x_fixed = restore_from_t(x_noisy, torch.full((len(x_noisy),), 0.70, device=DEVICE), steps=4)
        # Ours: Automatic Blind T_MAP(x_noisy) via q_phi -> restore in 4 steps!
        t_inferred = infer_t_qphi_map(x_noisy)
        x_blind_ours = restore_from_t(x_noisy, t_inferred, steps=4)
        # Oracle: known ground-truth true_t -> restore in 4 steps!
        x_oracle_t = restore_from_t(x_noisy, torch.full((len(x_noisy),), true_t, device=DEVICE), steps=4)

        rec = {
            "raw_mmd2": round(mmd_raw, 2), "raw_nll": round(nll_raw, 3),
            "inferred_t_mean": round(float(t_inferred.mean().item()), 3),
            "fixed_t070_mmd2": round(compute_mmd2_rbf(x_fixed, data_ref), 2),
            "fixed_t070_nll": round(compute_exact_nll(x_fixed, data_ref), 3),
            "blind_qPhi_mmd2": round(compute_mmd2_rbf(x_blind_ours, data_ref), 2),
            "blind_qPhi_nll": round(compute_exact_nll(x_blind_ours, data_ref), 3),
            "known_t_oracle_mmd2": round(compute_mmd2_rbf(x_oracle_t, data_ref), 2),
            "known_t_oracle_nll": round(compute_exact_nll(x_oracle_t, data_ref), 3),
        }
        res["blind_restoration"][f"true_t={true_t}"] = rec
        print(
            f"  true_t={true_t:.2f} (inferred={rec['inferred_t_mean']:.3f}) | "
            f"Noisy={rec['raw_mmd2']:5.1f}/{rec['raw_nll']:.2f} | "
            f"Fixed(0.70)={rec['fixed_t070_mmd2']:5.2f}/{rec['fixed_t070_nll']:.2f} | "
            f"Blind_qPhi={rec['blind_qPhi_mmd2']:5.2f}/{rec['blind_qPhi_nll']:.2f} | "
            f"Known_t_Oracle={rec['known_t_oracle_mmd2']:5.2f}/{rec['known_t_oracle_nll']:.2f}"
        )
    return res


def main():
    t0 = time.time()
    out = {}
    out["Ring"] = run_all_on_dataset("Ring", sample_ring)
    out["Two-Rings"] = run_all_on_dataset("Two-Rings", sample_two_rings)
    out["8-Gaussians"] = run_all_on_dataset("8-Gaussians", sample_8_gaussians)
    p = OUT_DIR / "verify_x1_time_refine_2d.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nAll 2D verifications complete in {time.time()-t0:.1f}s! Saved {p}")


if __name__ == "__main__":
    main()
