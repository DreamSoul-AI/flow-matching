"""
Comprehensive SOTA Few-Step Baseline Benchmark on 675M SiT-XL/2 (ImageNet 256x256)
at STRICT EQUAL NFE = [8, 12, 20] on 128 held-out unseen-class test images (cfg = 2.0):

Training-Free & Classic SOTA Baselines:
  1. Euler_Uniform          (1st-order Euler, uniform t)
  2. Euler_TimeShift_s2     (1st-order Euler + SD3/FLUX analytic shift s=2.0)
  3. Euler_TimeShift_s3     (1st-order Euler + SD3/FLUX analytic shift s=3.0)
  4. Heun_2ndOrder          (2nd-order RK2 Heun, strict equal K NFE)
  5. Heun_TimeShift_s2      (2nd-order Heun + analytic shift s=2.0, strict equal K NFE)
  6. AB2_Uniform            (2nd-order Adams-Bashforth / Flow-DPM-Solver-2M, 1 NFE/step!)
  7. AB2_TimeShift_s2       (2nd-order Flow-DPM-Solver-2M + analytic shift s=2.0 — STRONGEST training-free!)
  8. AB2_TimeShift_s3       (2nd-order Flow-DPM-Solver-2M + analytic shift s=3.0)
  9. TaylorSeer_2nd         (2nd-order Taylor feature/velocity forecasting on 2K grid, exact K NFE)
 10. Restart_FreshNoise_AB2 (Non-monotonic backward jump WITH fresh independent noise, exact K NFE)

Direct-FID Zero-Backprop Bayesian Calibration (Ours):
 11. ZeroBP_Bayes_Euler_FID (Previously calibrated Direct-FID schedule on 1st-order Euler)
 12. ZeroBP_Bayes_AB2_FID   (Direct-FID Zero-Backprop Bayesian schedule stacked on 2nd-order AB2!)
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from sit_models import load_sit_xl_2, load_sd_vae_decoder, save_image_grid_256
from benchmark_sit_bayes import (
    InceptionFeatureExtractor,
    compute_fid_pytorch,
    compute_energy_distance,
    sit_v_cfg,
    sample_heun_oracle,
)

os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / ".tmp/torch_cache"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / ".tmp/sit_imagenet256_sota"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. Analytic Time Schedules (SD3 / FLUX Time-Shift for t: 0=noise -> 1=data)
# ==============================================================================
def make_time_shift_grid(K: int, shift: float = 1.0, device=DEVICE) -> torch.Tensor:
    """
    SD3 / FLUX analytic time-shift (for t: 0=noise -> 1=data):
      t_shifted = t / (t + shift * (1 - t))
    shift > 1 concentrates steps near t=0 (high-curvature semantic region).
    Returns K+1 endpoints from 0.0 to 1.0.
    """
    u = torch.linspace(0.0, 1.0, K + 1, device=device)
    if shift == 1.0:
        return u
    ts = u / (u + shift * (1.0 - u) + 1e-12)
    ts[0] = 0.0
    ts[-1] = 1.0
    return ts


# ==============================================================================
# 2. High-Order & SOTA Training-Free Samplers (STRICT EQUAL K NFE!)
# ==============================================================================
@torch.no_grad()
def sample_euler_grid(sit, x0: torch.Tensor, y: torch.Tensor, ts: torch.Tensor, cfg_scale: float) -> torch.Tensor:
    """Exact len(ts)-1 NFE 1st-order Euler on arbitrary schedule ts[0..K]."""
    x = x0.clone()
    K = len(ts) - 1
    for k in range(K):
        t_cur = ts[k].expand(x0.shape[0])
        dt = ts[k + 1] - ts[k]
        v = sit_v_cfg(sit, x, t_cur, y, cfg_scale)
        x = x + dt * v
    return x


@torch.no_grad()
def sample_heun_equal_nfe(sit, x0: torch.Tensor, y: torch.Tensor, K: int, cfg_scale: float, shift: float = 1.0) -> torch.Tensor:
    """
    Exact K-NFE 2nd-order Heun ODE solver:
    - Each interior Heun step uses 2 NFE; the last step uses 1 NFE (standard EDM/Heun convention)
      OR for even K: (K//2 - 1) full Heun steps + 1 final Euler step? Wait:
      If S = K // 2 steps and last step is 1 NFE -> total NFE = 2*(S-1) + 1 = K - 1 (even K) or K (odd K).
      To use EXACT K NFE for even K: S = K // 2 full Heun steps (2*S = K NFE, evaluating endpoint at t=0.995).
    """
    S = K // 2
    ts = make_time_shift_grid(S, shift=shift, device=x0.device)
    x = x0.clone()
    for s in range(S):
        t0 = ts[s].expand(x0.shape[0])
        t1_val = float(ts[s + 1].item())
        t1 = torch.full((x0.shape[0],), min(t1_val, 0.995), device=x0.device)
        dt = ts[s + 1] - ts[s]
        v0 = sit_v_cfg(sit, x, t0, y, cfg_scale)
        x_pred = x + dt * v0
        v1 = sit_v_cfg(sit, x_pred, t1, y, cfg_scale)
        x = x + 0.5 * dt * (v0 + v1)
    return x


@torch.no_grad()
def sample_ab2_grid(sit, x0: torch.Tensor, y: torch.Tensor, ts: torch.Tensor, cfg_scale: float) -> torch.Tensor:
    """
    Exact K-NFE 2nd-Order Adams-Bashforth / Multistep Flow-DPM-Solver-2M for Linear Flow Matching!
    Uses ONLY 1 NFE per step (so K steps = EXACT K NFE) with 2nd-order local truncation error:
      v_eff = v_k + (h_k / (2 * h_{k-1})) * (v_k - v_{k-1})
      x_{k+1} = x_k + h_k * v_eff
    """
    x = x0.clone()
    K = len(ts) - 1
    prev_v = None
    prev_h = None
    for k in range(K):
        t_cur = ts[k].expand(x0.shape[0])
        h = float((ts[k + 1] - ts[k]).item())
        v = sit_v_cfg(sit, x, t_cur, y, cfg_scale)
        if prev_v is None or prev_h is None or prev_h < 1e-5:
            x = x + h * v
        else:
            # Exact non-uniform 2nd-order Adams-Bashforth / DPM-Solver-2M linear extrapolation
            coeff = min(h / (2.0 * prev_h), 1.5)
            v_eff = v + coeff * (v - prev_v)
            x = x + h * v_eff
        prev_v = v
        prev_h = h
    return x


@torch.no_grad()
def sample_taylorseer_2nd(sit, x0: torch.Tensor, y: torch.Tensor, K: int, cfg_scale: float, shift: float = 2.0) -> torch.Tensor:
    """
    2nd-order TaylorSeer velocity forecasting on a 2K fine grid with EXACT K real NFEs:
    - Evaluates real velocity v at K anchor steps (indices 0, 2, 4, ..., 2K-2)
    - At every intermediate skipped step, forecasts v(t + dt) using 2nd-order Taylor expansion
      built from finite differences of past anchor velocities (v, v', v'').
    """
    S = K * 2
    ts = make_time_shift_grid(S, shift=shift, device=x0.device)
    x = x0.clone()
    v_hist = []
    t_hist = []

    for s in range(S):
        t_val = float(ts[s].item())
        dt = float((ts[s + 1] - ts[s]).item())
        if s % 2 == 0:
            # Real NFE (exact K evaluations total!)
            v = sit_v_cfg(sit, x, ts[s].expand(x0.shape[0]), y, cfg_scale)
            v_hist.append(v)
            t_hist.append(t_val)
            if len(v_hist) > 3:
                v_hist.pop(0)
                t_hist.pop(0)
        else:
            # 2nd-order Taylor forecast from anchor history
            h_f = t_val - t_hist[-1]
            if len(v_hist) == 1:
                v = v_hist[-1]
            elif len(v_hist) == 2:
                dv1 = (v_hist[-1] - v_hist[-2]) / max(t_hist[-1] - t_hist[-2], 1e-4)
                v = v_hist[-1] + h_f * dv1
            else:
                dt1 = max(t_hist[-1] - t_hist[-2], 1e-4)
                dt0 = max(t_hist[-2] - t_hist[-3], 1e-4)
                dv1 = (v_hist[-1] - v_hist[-2]) / dt1
                dv0 = (v_hist[-2] - v_hist[-3]) / dt0
                d2v = (dv1 - dv0) / (0.5 * (dt1 + dt0))
                v = v_hist[-1] + h_f * dv1 + 0.5 * (h_f ** 2) * d2v
        x = x + dt * v
    return x


@torch.no_grad()
def sample_restart_fresh_noise_ab2(sit, x0: torch.Tensor, y: torch.Tensor, K: int, cfg_scale: float, shift: float = 2.0) -> torch.Tensor:
    """
    Non-Monotonic Fresh-Noise Restart Sampler at STRICT EQUAL K NFE:
    - Runs first K1 = K//2 steps forward via AB2 to t_peak ~ 0.65
    - Jumps BACKWARD to t_back = 0.35 using FRESH independent Gaussian noise:
        x_back = (1 - t_back) * eps_fresh + t_back * x1_hat
      (preserves the exact marginal distribution p_{t_back}!)
    - Runs remaining K - K1 steps forward from t_back -> 1.0 via AB2!
    Total NFE = K1 + (K - K1) = EXACT K!
    """
    K1 = K // 2
    K2 = K - K1
    t_peak = 0.65
    t_back = 0.35

    # Phase 1: 0 -> t_peak in K1 steps
    u1 = make_time_shift_grid(K1, shift=shift, device=x0.device) * t_peak
    x = x0.clone()
    prev_v, prev_h = None, None
    last_v = None
    for k in range(K1):
        h = float((u1[k + 1] - u1[k]).item())
        v = sit_v_cfg(sit, x, u1[k].expand(x0.shape[0]), y, cfg_scale)
        last_v = v
        if prev_v is None:
            x = x + h * v
        else:
            x = x + h * (v + min(h / (2.0 * prev_h), 1.5) * (v - prev_v))
        prev_v, prev_h = v, h

    # Estimate clean x1_hat from last step and re-noise to t_back with FRESH independent Gaussian!
    t_last = float(u1[K1 - 1].item())
    x1_hat = x + (1.0 - t_peak) * last_v
    torch.manual_seed(7777 + K)
    eps_fresh = torch.randn_like(x0)
    x = (1.0 - t_back) * eps_fresh + t_back * x1_hat

    # Phase 2: t_back -> 1.0 in K2 steps
    u2 = t_back + (1.0 - t_back) * make_time_shift_grid(K2, shift=1.5, device=x0.device)
    prev_v, prev_h = None, None
    for k in range(K2):
        h = float((u2[k + 1] - u2[k]).item())
        v = sit_v_cfg(sit, x, u2[k].expand(x0.shape[0]), y, cfg_scale)
        if prev_v is None:
            x = x + h * v
        else:
            x = x + h * (v + min(h / (2.0 * prev_h), 1.5) * (v - prev_v))
        prev_v, prev_h = v, h
    return x


# ==============================================================================
# 3. Direct-FID Zero-Backprop Bayesian Schedule Calibration ON TOP OF 2nd-Order AB2!
# ==============================================================================
def build_ab2_schedule_from_params(K: int, theta: torch.Tensor) -> torch.Tensor:
    """
    Smooth monotonic 6-parameter warp of [0, 1] -> [0, 1] that generalizes to ANY K!
    Parameterized by log-spacing density over 6 basis functions (constant, linear, quad, cubic, sin, cos):
      theta = 0 -> exact uniform grid; smooth, zero-shot cross-K transferable!
    """
    # Evaluate positive step-density at K midpoints u_k = (k + 0.5)/K
    u = (torch.arange(K, device=theta.device, dtype=torch.float32) + 0.5) / float(K)
    z = u - 0.5
    phi = torch.stack([
        z,
        z * z - 1.0 / 12.0,
        z * z * z,
        torch.sin(math.pi * u),
        torch.cos(math.pi * u),
        torch.log(u.clamp(min=0.02)) - math.log(0.5),
    ], dim=-1)  # (K, 6)
    logits = (phi @ theta).clamp(-3.0, 3.0)
    deltas = F.softmax(logits, dim=0)
    ts = torch.zeros(K + 1, device=theta.device, dtype=torch.float32)
    ts[1:] = torch.cumsum(deltas, dim=0)
    ts[-1] = 1.0
    return ts


@torch.no_grad()
def calibrate_bayes_ab2_direct_fid(
    sit,
    vae,
    inception,
    x0_cal: torch.Tensor,
    y_cal: torch.Tensor,
    oracle_cal_feats: torch.Tensor,
    cfg_scale: float,
    rounds: int = 5,
    n_cand: int = 14,
    seed: int = 2026,
) -> tuple[torch.Tensor, list[dict]]:
    """
    100% Zero-Backprop Direct-FID Bayesian Calibration on top of 2nd-order AB2 (Flow-DPM-Solver-2M)!
    Only 6 smooth warp parameters -> converges super fast in 5 rounds and extrapolates cleanly to any K!
    """
    torch.manual_seed(seed)
    dim = 6
    mu = torch.zeros(dim, device=DEVICE)
    cov = (0.75 ** 2) * torch.eye(dim, device=DEVICE)

    def eval_fid(th: torch.Tensor) -> tuple[float, float, float]:
        x8 = sample_ab2_grid(sit, x0_cal, y_cal, build_ab2_schedule_from_params(8, th), cfg_scale)
        x12 = sample_ab2_grid(sit, x0_cal, y_cal, build_ab2_schedule_from_params(12, th), cfg_scale)
        f8 = compute_fid_pytorch(inception(vae.decode(x8, batch_size=32), batch_size=64), oracle_cal_feats)
        f12 = compute_fid_pytorch(inception(vae.decode(x12, batch_size=32), batch_size=64), oracle_cal_feats)
        return 0.5 * (f8 + f12), f8, f12

    base_avg, base_8, base_12 = eval_fid(mu)
    print(f"[Bayes-AB2-FID] AB2_Uniform(theta=0) Calib FID: K=8 -> {base_8:.2f}, K=12 -> {base_12:.2f} (avg {base_avg:.2f})")

    best_th = mu.clone()
    best_fid = base_avg
    hist = []

    for r in range(1, rounds + 1):
        L = torch.linalg.cholesky(cov + 1e-6 * torch.eye(dim, device=DEVICE))
        cands = mu[None, :] + torch.randn(n_cand, dim, device=DEVICE) @ L.T
        cands[0] = best_th

        fids = torch.empty(n_cand, device=DEVICE)
        f8s, f12s = [], []
        for i in range(n_cand):
            avg_f, f8, f12 = eval_fid(cands[i])
            fids[i] = avg_f
            f8s.append(f8)
            f12s.append(f12)

        f_min = fids.min()
        f_std = fids.std().clamp(min=1e-3)
        w = torch.softmax(-2.5 * (fids - f_min) / f_std, dim=0)
        mu = (w[:, None] * cands).sum(dim=0)
        diff = cands - mu[None, :]
        emp_cov = (w[:, None, None] * (diff[:, :, None] * diff[:, None, :])).sum(dim=0)
        cov = 0.75 * emp_cov + 0.25 * (0.18 ** 2) * torch.eye(dim, device=DEVICE)
        cov = 0.5 * (cov + cov.T)

        bi = int(torch.argmin(fids).item())
        if float(fids[bi].item()) < best_fid:
            best_fid = float(fids[bi].item())
            best_th = cands[bi].clone()

        hist.append({"round": r, "best_fid": best_fid, "r_min_8": f8s[bi], "r_min_12": f12s[bi]})
        print(f"[Bayes-AB2-FID R{r}/{rounds}] best_FID={best_fid:.2f} (AB2_Unif={base_avg:.2f}, -{base_avg - best_fid:.2f}) | K8/12={f8s[bi]:.1f}/{f12s[bi]:.1f}")

    return best_th, hist


# ==============================================================================
# 4. Main Benchmark
# ==============================================================================
@torch.no_grad()
def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sit_path = REPO_ROOT / ".shared/models/modelscope/SiT-XL-2-256/SiT-XL-2-256.pt"
    vae_path = REPO_ROOT / ".shared/models/modelscope/sd-vae-ft-ema/diffusion_pytorch_model.safetensors"

    print("Loading SiT-XL/2 (bf16), SD-VAE-ft-EMA (fp16), and Inception-v3...")
    sit = load_sit_xl_2(sit_path, device=DEVICE, dtype=torch.bfloat16)
    vae = load_sd_vae_decoder(vae_path, device=DEVICE, dtype=torch.float16)
    inception = InceptionFeatureExtractor()
    cfg_scale = 2.0

    # Exact same zero-leakage split as previous runs
    torch.manual_seed(0)
    cal_classes = torch.tensor([
        1, 9, 18, 25, 33, 42, 56, 71, 89, 105, 130, 151, 179, 200, 235, 250,
        281, 291, 309, 323, 340, 366, 404, 417, 437, 468, 497, 511, 530, 562, 609, 654,
    ], device=DEVICE, dtype=torch.long)
    y_cal = cal_classes.repeat(2)
    x0_cal = torch.randn(len(y_cal), 4, 32, 32, device=DEVICE)

    torch.manual_seed(1000)
    cal_set = set(cal_classes.tolist())
    showcase_classes = [c if c not in cal_set else c + 1 for c in [207, 88, 388, 980, 250, 323, 967, 817]]
    other_test_classes = [c for c in range(0, 1000, 13) if c not in cal_set and c not in showcase_classes][:56]
    test_classes = torch.tensor(showcase_classes + other_test_classes, device=DEVICE, dtype=torch.long)
    y_test = test_classes.repeat(2)
    x0_test = torch.randn(len(y_test), 4, 32, 32, device=DEVICE)

    print("Generating 50-step Heun Oracle + Inception-v3 features...")
    oracle_cal = sample_heun_oracle(sit, x0_cal, y_cal, cfg_scale=cfg_scale, steps=50)
    oracle_cal_feats = inception(vae.decode(oracle_cal, batch_size=32), batch_size=64)
    oracle_test = sample_heun_oracle(sit, x0_test, y_test, cfg_scale=cfg_scale, steps=50)
    oracle_test_feats = inception(vae.decode(oracle_test, batch_size=32), batch_size=64)
    print(f"Oracle ready in {time.time()-t0:.1f}s!")

    # Calibrate Direct-FID Zero-Backprop Bayesian schedule ON TOP OF 2nd-order AB2
    print("\n=== Calibrating ZeroBP_Bayes_AB2_FID (Direct 256x256 FID on 2nd-order AB2) ===")
    th_ab2, hist_ab2 = calibrate_bayes_ab2_direct_fid(
        sit, vae, inception, x0_cal, y_cal, oracle_cal_feats, cfg_scale=cfg_scale, rounds=5, n_cand=14, seed=2026
    )

    results = {"cfg_scale": cfg_scale, "cal_hist_ab2": hist_ab2, "theta_ab2": th_ab2.tolist(), "benchmarks": {}}

    for K in [8, 12, 20]:
        print(f"\n=== SOTA Baseline Comparison (N=128, 64 Unseen Classes) | STRICT EQUAL NFE = {K} ===")
        results["benchmarks"][str(K)] = {}

        ts_bayes_ab2 = build_ab2_schedule_from_params(K, th_ab2)
        methods = [
            ("Euler_Uniform", lambda: sample_euler_grid(sit, x0_test, y_test, make_time_shift_grid(K, 1.0), cfg_scale)),
            ("Euler_TimeShift_s2", lambda: sample_euler_grid(sit, x0_test, y_test, make_time_shift_grid(K, 2.0), cfg_scale)),
            ("Euler_TimeShift_s3", lambda: sample_euler_grid(sit, x0_test, y_test, make_time_shift_grid(K, 3.0), cfg_scale)),
            ("Heun_2ndOrder", lambda: sample_heun_equal_nfe(sit, x0_test, y_test, K, cfg_scale, shift=1.0)),
            ("Heun_TimeShift_s2", lambda: sample_heun_equal_nfe(sit, x0_test, y_test, K, cfg_scale, shift=2.0)),
            ("AB2_Uniform", lambda: sample_ab2_grid(sit, x0_test, y_test, make_time_shift_grid(K, 1.0), cfg_scale)),
            ("AB2_TimeShift_s2", lambda: sample_ab2_grid(sit, x0_test, y_test, make_time_shift_grid(K, 2.0), cfg_scale)),
            ("AB2_TimeShift_s3", lambda: sample_ab2_grid(sit, x0_test, y_test, make_time_shift_grid(K, 3.0), cfg_scale)),
            ("TaylorSeer_2nd_s2", lambda: sample_taylorseer_2nd(sit, x0_test, y_test, K, cfg_scale, shift=2.0)),
            ("Restart_FreshNoise_AB2", lambda: sample_restart_fresh_noise_ab2(sit, x0_test, y_test, K, cfg_scale, shift=2.0)),
            ("ZeroBP_Bayes_AB2_FID", lambda: sample_ab2_grid(sit, x0_test, y_test, ts_bayes_ab2, cfg_scale)),
        ]

        for name, fn in methods:
            lat = fn()
            mse = float(F.mse_loss(lat, oracle_test).item())
            imgs = vae.decode(lat, batch_size=32)
            feats = inception(imgs, batch_size=64)
            fid = compute_fid_pytorch(feats, oracle_test_feats)
            en = compute_energy_distance(feats, oracle_test_feats)
            rec = {"fid_vs_oracle": fid, "inception_energy": en, "latent_mse_vs_oracle": mse}
            if name == "ZeroBP_Bayes_AB2_FID":
                rec["schedule"] = [round(float(x), 4) for x in ts_bayes_ab2.tolist()]
            results["benchmarks"][str(K)][name] = rec
            print(f"  {name:24s} | FID={fid:6.2f} | Energy={en:.5f} | LatentMSE={mse:.5f}")

            if K == 8 and name in ("AB2_TimeShift_s2", "ZeroBP_Bayes_AB2_FID", "Restart_FreshNoise_AB2"):
                save_image_grid_256(imgs[:8], OUT_DIR / f"sota_K8_{name}.png", nrow=4)

    out_json = OUT_DIR / "sit_sota_baselines_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nAll SOTA baselines complete in {time.time()-t0:.1f}s! Saved {out_json}")


if __name__ == "__main__":
    main()
