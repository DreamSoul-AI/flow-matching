"""
Direct Black-Box FID Zero-Backprop Bayesian Calibration on Pretrained 675M SiT-XL/2 (ImageNet 256x256):
  Head-to-Head Comparison of:
    1. Euler_Uniform
    2. EasyCache_Euler
    3. TeaCache_Euler
    4. ZeroBP_Bayes_Monotonic_FID  (Direct Inception-v3 FID calibration, monotonic dt > 0)
    5. ZeroBP_Bayes_NonMono_FID    (Direct Inception-v3 FID calibration, UNCONSTRAINED non-monotonic dt in [-0.45, +0.65] + anchored-x0 re-interpolation)

Key Design Fixes vs v1 (Paired Latent MSE):
  - Calibration objective is 100% REAL DECODED 256x256 INCEPTION-v3 FID (impossible for backprop, effortless for Zero-Backprop Bayesian!)
  - Unbiased step parameterization: t_next = clamp(t_cur + 1/K + 0.55 * tanh(psi @ theta), 0.02, 0.97)
    -> At theta = 0: exact Euler_Uniform
    -> Backward jumps occur naturally within < 0.5 std of the prior (NO monotonic logit anchor bias!)
  - Strict zero-leakage split: 64 cal images (32 classes, K in {8, 12}) vs 128 held-out test images (64 unseen classes, disjoint seeds, K in {8, 12, 20}).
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
    sample_euler_uniform,
    sample_easycache_euler,
    sample_teacache_euler,
    build_basis_18d,
)

os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / ".tmp/torch_cache"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / ".tmp/sit_imagenet256_fid"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def sample_step_policy(
    sit,
    x0: torch.Tensor,
    y: torch.Tensor,
    K: int,
    cfg_scale: float,
    theta_mu: torch.Tensor,
    theta_cov: torch.Tensor | None = None,
    allow_backward: bool = True,
    sigma0: float = 0.04,
    deterministic: bool = True,
) -> tuple[torch.Tensor, dict]:
    """
    Unbiased step-size Bayesian Time Policy:
      t_next = t_cur + (1/K) + 0.55 * tanh(psi @ theta + noise)
    - When allow_backward=True: t_next can freely jump backward (t_next < t_cur) via anchored-x0 re-interpolation!
    - When allow_backward=False: dt is clamped >= 0.01 (strictly monotonic ablation).
    - On k == K - 2: t_next clamped to [0.85, 0.97] so final NFE reads out clean high-frequency details.
    """
    N = x0.shape[0]
    x_cur = x0.clone()
    t_cur = torch.zeros(N, device=x0.device)
    dt_prev = torch.zeros(N, device=x0.device)
    log_K = torch.full((N,), math.log(K / 12.0), device=x0.device)

    back_jumps = 0
    total_trans = 0
    t_history = [0.0]

    for k in range(K):
        v = sit_v_cfg(sit, x_cur, t_cur, y, cfg_scale)
        t_view = t_cur[:, None, None, None]
        x1_hat = x_cur + (1.0 - t_view) * v

        if k == K - 1:
            return x1_hat, {
                "back_jump_rate": back_jumps / max(total_trans, 1),
                "mean_t_schedule": t_history,
            }

        denom = (1.0 - t_view).clamp(min=0.05)
        score = (t_view * v - x_cur) / denom
        sw_raw = (v * score).flatten(1).mean(dim=1)
        score_work = torch.tanh(sw_raw / 4.0)

        s_norm = torch.full((N,), float(k + 1) / float(K), device=x0.device)
        u_next = torch.full((N,), float(k + 1) / float(K), device=x0.device).clamp(0.02, 0.98)
        psi = build_basis_18d(t_cur, s_norm, u_next, log_K, dt_prev, score_work)

        raw = psi @ theta_mu
        if not deterministic and theta_cov is not None:
            epistemic_var = torch.einsum("ni,ij,nj->n", psi, theta_cov, psi).clamp(min=0.0)
            std_next = torch.sqrt(sigma0 ** 2 + epistemic_var)
            raw = raw + std_next * torch.randn_like(raw)

        if allow_backward:
            dt_step = (1.0 / float(K)) + 0.55 * torch.tanh(raw)
            t_next = (t_cur + dt_step).clamp(0.02, 0.97)
        else:
            dt_step = ((1.0 / float(K)) + 0.55 * torch.tanh(raw)).clamp(min=0.01)
            t_next = (t_cur + dt_step).clamp(0.02, 0.97)

        # Ensure final NFE is at high-t clean readout window
        if k == K - 2:
            t_next = t_next.clamp(0.85, 0.97)

        dt = t_next - t_cur
        is_back = dt < 0.0
        back_jumps += int(is_back.sum().item())
        total_trans += N

        t_next_view = t_next[:, None, None, None]
        x_fwd = x_cur + dt[:, None, None, None] * v
        x_bwd = (1.0 - t_next_view) * x0 + t_next_view * x1_hat
        x_cur = torch.where(is_back[:, None, None, None], x_bwd, x_fwd)

        dt_prev = dt.clamp(-0.6, 0.6)
        t_cur = t_next
        t_history.append(t_cur.mean().item())

    return x_cur, {"back_jump_rate": 0.0, "mean_t_schedule": t_history}


@torch.no_grad()
def calibrate_direct_fid_zero_bp(
    sit,
    vae,
    inception,
    x0_cal: torch.Tensor,
    y_cal: torch.Tensor,
    oracle_cal_feats: torch.Tensor,
    cfg_scale: float,
    allow_backward: bool,
    tag: str,
    rounds: int = 6,
    n_cand: int = 16,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """
    100% Zero-Backprop Bayesian Calibration optimizing REAL DECODED 256x256 INCEPTION-v3 FID directly!
    """
    torch.manual_seed(seed)
    dim = 18
    mu = torch.zeros(dim, device=DEVICE)
    # Wider initial prior (0.65) so non-monotonic backward jumps are genuinely explored in Round 1!
    cov = (0.65 ** 2) * torch.eye(dim, device=DEVICE)

    def eval_fid(th: torch.Tensor) -> tuple[float, float, float, float]:
        x8, info8 = sample_step_policy(sit, x0_cal, y_cal, K=8, cfg_scale=cfg_scale, theta_mu=th, allow_backward=allow_backward, deterministic=True)
        x12, info12 = sample_step_policy(sit, x0_cal, y_cal, K=12, cfg_scale=cfg_scale, theta_mu=th, allow_backward=allow_backward, deterministic=True)
        f8 = inception(vae.decode(x8, batch_size=32), batch_size=64)
        f12 = inception(vae.decode(x12, batch_size=32), batch_size=64)
        fid8 = compute_fid_pytorch(f8, oracle_cal_feats)
        fid12 = compute_fid_pytorch(f12, oracle_cal_feats)
        br = 0.5 * (info8["back_jump_rate"] + info12["back_jump_rate"])
        return 0.5 * (fid8 + fid12), fid8, fid12, br

    base_avg, base_8, base_12, _ = eval_fid(mu)
    print(f"[{tag}] Euler(theta=0) Calib FID: K=8 -> {base_8:.2f}, K=12 -> {base_12:.2f} (avg {base_avg:.2f})")

    best_theta = mu.clone()
    best_fid = base_avg
    best_br = 0.0
    history = []

    for r in range(1, rounds + 1):
        L = torch.linalg.cholesky(cov + 1e-6 * torch.eye(dim, device=DEVICE))
        eps = torch.randn(n_cand, dim, device=DEVICE)
        cands = mu[None, :] + eps @ L.T
        cands[0] = best_theta

        fids = torch.empty(n_cand, device=DEVICE)
        brs = []
        fid8s = []
        fid12s = []
        for i in range(n_cand):
            avg_f, f8, f12, br = eval_fid(cands[i])
            fids[i] = avg_f
            brs.append(br)
            fid8s.append(f8)
            fid12s.append(f12)

        f_min = fids.min()
        f_std = fids.std().clamp(min=1e-3)
        w = torch.softmax(-2.2 * (fids - f_min) / f_std, dim=0)

        mu_new = (w[:, None] * cands).sum(dim=0)
        diff = cands - mu_new[None, :]
        emp_cov = (w[:, None, None] * (diff[:, :, None] * diff[:, None, :])).sum(dim=0)
        shrink = 0.25
        cov = (1.0 - shrink) * emp_cov + shrink * (0.20 ** 2) * torch.eye(dim, device=DEVICE)
        cov = 0.5 * (cov + cov.T)
        mu = mu_new

        bi = int(torch.argmin(fids).item())
        if float(fids[bi].item()) < best_fid:
            best_fid = float(fids[bi].item())
            best_theta = cands[bi].clone()
            best_br = brs[bi]

        rec = {
            "round": r,
            "best_fid": best_fid,
            "round_min_fid": float(fids[bi].item()),
            "round_min_fid8": fid8s[bi],
            "round_min_fid12": fid12s[bi],
            "round_mean_fid": float(fids.mean().item()),
            "round_mean_back_rate": sum(brs) / len(brs),
            "best_back_rate": best_br,
        }
        history.append(rec)
        print(
            f"[{tag} R{r}/{rounds}] best_FID={best_fid:.2f} (Euler={base_avg:.2f}, -{base_avg - best_fid:.2f}) | "
            f"R_min(8/12)={fid8s[bi]:.1f}/{fid12s[bi]:.1f} | best_back={best_br*100:.1f}% | "
            f"explored_back={rec['round_mean_back_rate']*100:.1f}%"
        )

    return best_theta, cov, history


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

    # Exact same zero-leakage split as v1
    torch.manual_seed(0)
    cal_classes = torch.tensor([
        1, 9, 18, 25, 33, 42, 56, 71, 89, 105, 130, 151, 179, 200, 235, 250,
        281, 291, 309, 323, 340, 366, 404, 417, 437, 468, 497, 511, 530, 562, 609, 654,
    ], device=DEVICE, dtype=torch.long)
    y_cal = cal_classes.repeat(2)  # 64 cal images
    x0_cal = torch.randn(len(y_cal), 4, 32, 32, device=DEVICE)

    torch.manual_seed(1000)
    cal_set = set(cal_classes.tolist())
    showcase_classes = [c if c not in cal_set else c + 1 for c in [207, 88, 388, 980, 250, 323, 967, 817]]
    other_test_classes = [c for c in range(0, 1000, 13) if c not in cal_set and c not in showcase_classes][:56]
    test_classes = torch.tensor(showcase_classes + other_test_classes, device=DEVICE, dtype=torch.long)
    y_test = test_classes.repeat(2)  # 128 unseen-class test images
    x0_test = torch.randn(len(y_test), 4, 32, 32, device=DEVICE)

    print("Generating 50-step Heun Oracle + Inception-v3 features...")
    oracle_cal = sample_heun_oracle(sit, x0_cal, y_cal, cfg_scale=cfg_scale, steps=50)
    oracle_cal_feats = inception(vae.decode(oracle_cal, batch_size=32), batch_size=64)

    oracle_test = sample_heun_oracle(sit, x0_test, y_test, cfg_scale=cfg_scale, steps=50)
    oracle_test_imgs = vae.decode(oracle_test, batch_size=32)
    oracle_test_feats = inception(oracle_test_imgs, batch_size=64)
    save_image_grid_256(oracle_test_imgs[:8], OUT_DIR / "fid_showcase_Oracle_Heun50.png", nrow=4)
    print(f"Oracle & Inception features ready in {time.time()-t0:.1f}s!")

    # Calibrate 1: STRICTLY MONOTONIC Direct-FID Bayesian Policy
    print("\n=== Calibrating ZeroBP_Bayes_Monotonic_FID (Direct 256x256 FID, dt >= 0.01) ===")
    th_mono, cov_mono, hist_mono = calibrate_direct_fid_zero_bp(
        sit, vae, inception, x0_cal, y_cal, oracle_cal_feats,
        cfg_scale=cfg_scale, allow_backward=False, tag="Mono-FID", rounds=6, n_cand=16, seed=2026,
    )

    # Calibrate 2: UNCONSTRAINED NON-MONOTONIC Direct-FID Bayesian Policy
    print("\n=== Calibrating ZeroBP_Bayes_NonMono_FID (Direct 256x256 FID, Unconstrained Non-Monotonic!) ===")
    th_nonmono, cov_nonmono, hist_nonmono = calibrate_direct_fid_zero_bp(
        sit, vae, inception, x0_cal, y_cal, oracle_cal_feats,
        cfg_scale=cfg_scale, allow_backward=True, tag="NonMono-FID", rounds=6, n_cand=16, seed=2026,
    )

    results = {
        "cfg_scale": cfg_scale,
        "calib_objective": "direct_decoded_256x256_inception_fid",
        "hist_mono": hist_mono,
        "hist_nonmono": hist_nonmono,
        "benchmarks": {},
    }

    for K in [8, 12, 20]:
        print(f"\n=== Held-Out Test (N=128, 64 Unseen Classes) | NFE = {K} ===")
        results["benchmarks"][str(K)] = {}

        methods = [
            ("Euler_Uniform", lambda: (sample_euler_uniform(sit, x0_test, y_test, K, cfg_scale), {})),
            ("EasyCache_Euler", lambda: (sample_easycache_euler(sit, x0_test, y_test, K, cfg_scale), {})),
            ("TeaCache_Euler", lambda: (sample_teacache_euler(sit, x0_test, y_test, K, cfg_scale), {})),
            ("ZeroBP_Bayes_Mono_FID", lambda: sample_step_policy(sit, x0_test, y_test, K, cfg_scale, th_mono, None, allow_backward=False, deterministic=True)),
            ("ZeroBP_Bayes_NonMono_FID", lambda: sample_step_policy(sit, x0_test, y_test, K, cfg_scale, th_nonmono, None, allow_backward=True, deterministic=True)),
            ("ZeroBP_Bayes_NonMono_Post", lambda: sample_step_policy(sit, x0_test, y_test, K, cfg_scale, th_nonmono, cov_nonmono, allow_backward=True, sigma0=0.03, deterministic=False)),
        ]

        for name, fn in methods:
            latents, info = fn()
            latent_mse = float(F.mse_loss(latents, oracle_test).item())
            imgs = vae.decode(latents, batch_size=32)
            feats = inception(imgs, batch_size=64)
            fid = compute_fid_pytorch(feats, oracle_test_feats)
            energy = compute_energy_distance(feats, oracle_test_feats)
            rec = {
                "fid_vs_oracle": fid,
                "inception_energy": energy,
                "latent_mse_vs_oracle": latent_mse,
                "back_jump_rate": info.get("back_jump_rate", 0.0),
                "mean_t_schedule": info.get("mean_t_schedule", []),
            }
            results["benchmarks"][str(K)][name] = rec
            extra = f" | back_jump={rec['back_jump_rate']*100:.1f}%" if "Bayes" in name else ""
            print(f"  {name:26s} | FID={fid:6.2f} | Energy={energy:.5f} | LatentMSE={latent_mse:.5f}{extra}")

            if K == 8 and name in ("Euler_Uniform", "ZeroBP_Bayes_Mono_FID", "ZeroBP_Bayes_NonMono_FID"):
                save_image_grid_256(imgs[:8], OUT_DIR / f"fid_showcase_K8_{name}.png", nrow=4)

    out_json = OUT_DIR / "sit_direct_fid_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDirect-FID benchmark complete in {time.time()-t0:.1f}s! Saved {out_json}")


if __name__ == "__main__":
    main()
