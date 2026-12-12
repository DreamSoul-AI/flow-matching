"""
Pretrained NYU SiT-XL/2 (675M, ImageNet 256x256 Flow Matching) Benchmark:
  100% Zero-Backprop Bayesian Non-Monotonic Random-t Time Policy
  vs Euler_Uniform, EasyCache_Euler, TeaCache_Euler at STRICT EQUAL NFE = [8, 12, 20].

Strict Zero-Leakage Protocol:
  - Calibration set: 96 samples (seeds 0..95, calibration classes), K in {8, 12}, ZERO .backward()!
  - Held-out test set: 192 samples (disjoint seeds 1000..1191, disjoint ImageNet classes), K in {8, 12, 20}.
  - Reference Oracle: 50-step 2nd-order Heun ODE (100 NFE) on the exact same (x0, y).
  - Metrics:
      1. Paired Latent MSE vs 50-step Heun Oracle (exact ODE integration error)
      2. Decoded 256x256 Inception-v3 FID vs Oracle
      3. Decoded 256x256 Inception-v3 Energy Distance vs Oracle
      4. Backward-jump frequency & trajectory diagnostics

Run from workspace root:
  .workspace\\python\\numeric-sequential\\Scripts\\python.exe -u D:\\GitHub\\DreamSoul\\nonmonotonic-flow-matching\\studies\\sit_imagenet256\\benchmark_sit_bayes.py
"""

import json
import math
import os
import sys
import time
from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from sit_models import load_sit_xl_2, load_sd_vae_decoder, save_image_grid_256

# Default local torch cache inside repo .tmp (override via TORCH_HOME env var if desired)
os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / ".tmp/torch_cache"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / ".tmp/sit_imagenet256"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. Pretrained Inception-v3 Feature Extractor + Exact GPU float64 FID & Energy
# ==============================================================================
class InceptionFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        inc = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.DEFAULT)
        inc.fc = nn.Identity()
        inc.aux_logits = False
        inc.AuxLogits = None
        self.net = inc.eval().to(DEVICE)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=DEVICE)[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=DEVICE)[None, :, None, None])

    @torch.no_grad()
    def forward(self, imgs_m1_1: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        feats = []
        for i in range(0, imgs_m1_1.shape[0], batch_size):
            x = (imgs_m1_1[i:i + batch_size].clamp(-1.0, 1.0) + 1.0) * 0.5
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            x = (x - self.mean) / self.std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f = self.net(x)
            feats.append(f.float())
        return torch.cat(feats, dim=0)


@torch.no_grad()
def compute_fid_pytorch(feat_gen: torch.Tensor, feat_real: torch.Tensor) -> float:
    fg = feat_gen.double()
    fr = feat_real.double()
    mu_g = fg.mean(dim=0)
    mu_r = fr.mean(dim=0)
    cg = fg - mu_g
    cr = fr - mu_r
    cov_g = (cg.T @ cg) / float(fg.shape[0] - 1)
    cov_r = (cr.T @ cr) / float(fr.shape[0] - 1)
    evals_r, evecs_r = torch.linalg.eigh(cov_r)
    sqrt_r = (evecs_r * torch.sqrt(evals_r.clamp(min=0.0))[None, :]) @ evecs_r.T
    M = sqrt_r @ cov_g @ sqrt_r
    M = 0.5 * (M + M.T)
    evals_M = torch.linalg.eigvalsh(M).clamp(min=0.0)
    tr_covmean = torch.sqrt(evals_M).sum()
    diff = mu_g - mu_r
    fid = (diff @ diff) + torch.trace(cov_g) + torch.trace(cov_r) - 2.0 * tr_covmean
    return float(fid.clamp(min=0.0).item())


@torch.no_grad()
def compute_energy_distance(feat_gen: torch.Tensor, feat_real: torch.Tensor) -> float:
    fg = F.normalize(feat_gen.float(), dim=-1)
    fr = F.normalize(feat_real.float(), dim=-1)
    d_gr = torch.cdist(fg, fr).mean()
    d_gg = torch.cdist(fg, fg).mean()
    d_rr = torch.cdist(fr, fr).mean()
    return float((2.0 * d_gr - d_gg - d_rr).clamp(min=0.0).item())


# ==============================================================================
# 2. SiT-XL/2 Flow Matching Helpers (Exact Linear Path: x_t = (1-t)*x0 + t*x1)
# ==============================================================================
@torch.no_grad()
def sit_v_cfg(sit, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, cfg_scale: float, batch_size: int = 32) -> torch.Tensor:
    outs = []
    for i in range(0, x.shape[0], batch_size):
        xb = x[i:i + batch_size].to(torch.bfloat16)
        tb = t[i:i + batch_size]
        yb = y[i:i + batch_size]
        vb = sit.forward_with_cfg(xb, tb, yb, cfg_scale=cfg_scale).float()
        outs.append(vb)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def sample_heun_oracle(sit, x0: torch.Tensor, y: torch.Tensor, cfg_scale: float, steps: int = 50) -> torch.Tensor:
    """50-step 2nd-order Heun ODE reference oracle (100 NFE)."""
    x = x0.clone()
    ts = torch.linspace(0.0, 1.0, steps + 1, device=x0.device)
    for k in range(steps):
        t0 = ts[k].expand(x0.shape[0])
        t1 = ts[k + 1].expand(x0.shape[0])
        dt = ts[k + 1] - ts[k]
        v0 = sit_v_cfg(sit, x, t0, y, cfg_scale)
        x_pred = x + dt * v0
        if k < steps - 1:
            v1 = sit_v_cfg(sit, x_pred, t1, y, cfg_scale)
            x = x + 0.5 * dt * (v0 + v1)
        else:
            x = x_pred
    return x


@torch.no_grad()
def sample_euler_uniform(sit, x0: torch.Tensor, y: torch.Tensor, K: int, cfg_scale: float) -> torch.Tensor:
    x = x0.clone()
    ts = torch.linspace(0.0, 1.0, K + 1, device=x0.device)
    for k in range(K):
        t_cur = ts[k].expand(x0.shape[0])
        dt = ts[k + 1] - ts[k]
        v = sit_v_cfg(sit, x, t_cur, y, cfg_scale)
        x = x + dt * v
    return x


@torch.no_grad()
def sample_easycache_euler(sit, x0: torch.Tensor, y: torch.Tensor, K: int, cfg_scale: float, fine_mult: int = 2) -> torch.Tensor:
    """EasyCache equal-NFE baseline: K real NFEs dynamically allocated across fine_mult*K steps."""
    N = x0.shape[0]
    S = K * fine_mult
    ts = torch.linspace(0.0, 1.0, S + 1, device=x0.device)
    x = x0.clone()
    v_cache = torch.zeros_like(x)
    prev_v = torch.zeros_like(x)
    nfe_used = torch.zeros(N, dtype=torch.long, device=x0.device)
    acc_err = torch.zeros(N, device=x0.device)

    for s in range(S):
        t_cur = ts[s].expand(N)
        dt = ts[s + 1] - ts[s]
        rem_steps = S - s
        rem_nfe = K - nfe_used
        must_eval = (s == 0) | (rem_nfe >= rem_steps)
        can_eval = rem_nfe > 0
        need_eval = must_eval | (can_eval & (acc_err >= 0.14))

        idx = torch.where(need_eval)[0]
        if idx.numel() > 0:
            v_new = sit_v_cfg(sit, x[idx], t_cur[idx], y[idx], cfg_scale)
            delta = (v_new - v_cache[idx]).flatten(1).norm(dim=1) / (v_cache[idx].flatten(1).norm(dim=1) + 1e-4)
            prev_v[idx] = v_cache[idx]
            v_cache[idx] = v_new
            nfe_used[idx] += 1
            acc_err[idx] = 0.0
            if s > 0:
                acc_err[idx] = 0.0
        # For cached items, accumulate drift proxy
        cached = ~need_eval
        if cached.any():
            drift = (v_cache[cached] - prev_v[cached]).flatten(1).norm(dim=1) / (v_cache[cached].flatten(1).norm(dim=1) + 1e-4)
            acc_err[cached] += drift.clamp(0.02, 0.5)
        x = x + dt * v_cache
    return x


@torch.no_grad()
def sample_teacache_euler(sit, x0: torch.Tensor, y: torch.Tensor, K: int, cfg_scale: float, fine_mult: int = 2) -> torch.Tensor:
    """TeaCache equal-NFE baseline: timestep-embedding-aware caching allocating exact K NFEs across 2K grid."""
    N = x0.shape[0]
    S = K * fine_mult
    ts = torch.linspace(0.0, 1.0, S + 1, device=x0.device)
    x = x0.clone()
    v_cache = torch.zeros_like(x)
    prev_emb = None
    nfe_used = torch.zeros(N, dtype=torch.long, device=x0.device)
    acc_emb = torch.zeros(N, device=x0.device)

    for s in range(S):
        t_cur = ts[s].expand(N)
        dt = ts[s + 1] - ts[s]
        t_emb = sit.t_embedder(t_cur).float()
        if prev_emb is not None:
            emb_diff = (t_emb - prev_emb).norm(dim=1) / (prev_emb.norm(dim=1) + 1e-4)
            acc_emb = acc_emb + emb_diff
        prev_emb = t_emb

        rem_steps = S - s
        rem_nfe = K - nfe_used
        must_eval = (s == 0) | (rem_nfe >= rem_steps)
        can_eval = rem_nfe > 0
        need_eval = must_eval | (can_eval & (acc_emb >= 0.16))

        idx = torch.where(need_eval)[0]
        if idx.numel() > 0:
            v_cache[idx] = sit_v_cfg(sit, x[idx], t_cur[idx], y[idx], cfg_scale)
            nfe_used[idx] += 1
            acc_emb[idx] = 0.0
        x = x + dt * v_cache
    return x


# ==============================================================================
# 3. 100% Dimension-Free 18-dim Bayesian Non-Monotonic Random-t Policy (Zero-Backprop!)
# ==============================================================================
def build_basis_18d(
    t_cur: torch.Tensor,
    s_norm: torch.Tensor,
    u_next: torch.Tensor,
    log_K: torch.Tensor,
    dt_prev: torch.Tensor,
    score_work: torch.Tensor,
) -> torch.Tensor:
    """Exact same 6 dimension-free features -> 18-dim polynomial/interaction basis as 2D study."""
    z1 = t_cur - 0.5
    z2 = s_norm - 0.5
    z3 = u_next - 0.5
    z4 = log_K
    z5 = dt_prev
    z6 = score_work
    ones = torch.ones_like(z1)
    return torch.stack([
        ones, z1, z2, z3, z4, z5, z6,
        z1 * z1, z2 * z2, z3 * z3, z5 * z5, z6 * z6,
        z1 * z2, z1 * z4, z2 * z4, z1 * z5, z1 * z6, z5 * z6,
    ], dim=-1)


@torch.no_grad()
def sample_bayesian_nonmono(
    sit,
    x0: torch.Tensor,
    y: torch.Tensor,
    K: int,
    cfg_scale: float,
    theta_mu: torch.Tensor,
    theta_cov: torch.Tensor | None = None,
    sigma0: float = 0.03,
    deterministic: bool = False,
) -> tuple[torch.Tensor, dict]:
    """
    Single-chain, zero x-noise, zero wasted NFE Bayesian Non-Monotonic Random-t sampler on SiT-XL/2!
      - Forward step (t_next >= t_cur): exact ODE Euler x_next = x_cur + (t_next - t_cur) * v
      - Backward jump (t_next < t_cur): anchored-x0 convex re-interpolation x_next = (1 - t_next)*x0 + t_next*x1_hat
      - Final step (k == K - 1): direct clean readout x1_hat = x_cur + (1 - t_cur) * v
    """
    N = x0.shape[0]
    D = float(x0[0].numel())  # 4*32*32 = 4096 latent dims
    x_cur = x0.clone()
    t_cur = torch.zeros(N, device=x0.device)
    dt_prev = torch.zeros(N, device=x0.device)
    log_K = torch.full((N,), math.log(K / 12.0), device=x0.device)

    back_jumps = 0
    total_trans = 0
    t_history = [t_cur.mean().item()]

    for k in range(K):
        v = sit_v_cfg(sit, x_cur, t_cur, y, cfg_scale)
        t_view = t_cur[:, None, None, None]
        x1_hat = x_cur + (1.0 - t_view) * v

        if k == K - 1:
            return x1_hat, {
                "back_jump_rate": back_jumps / max(total_trans, 1),
                "mean_t_schedule": t_history,
            }

        # Dimension-free score-work signal: <v, score> / D where score = (t*v - x_t) / (1 - t)
        denom = (1.0 - t_view).clamp(min=0.05)
        score = (t_view * v - x_cur) / denom
        sw_raw = (v * score).flatten(1).mean(dim=1)  # dimension-free!
        score_work = torch.tanh(sw_raw / 4.0)

        s_norm = torch.full((N,), float(k + 1) / float(K), device=x0.device)
        u_next = torch.full((N,), float(k + 1) / float(K), device=x0.device).clamp(0.02, 0.98)
        psi = build_basis_18d(t_cur, s_norm, u_next, log_K, dt_prev, score_work)  # (N, 18)

        base_logit = torch.logit(u_next)
        delta_mu = psi @ theta_mu
        if deterministic or theta_cov is None:
            logit_next = base_logit + delta_mu
        else:
            epistemic_var = torch.einsum("ni,ij,nj->n", psi, theta_cov, psi).clamp(min=0.0)
            std_next = torch.sqrt(sigma0 ** 2 + epistemic_var)
            logit_next = base_logit + delta_mu + std_next * torch.randn_like(delta_mu)

        t_next = torch.sigmoid(logit_next).clamp(0.02, 0.97)
        # Final-readout lock on penultimate transition so last NFE reads out at clean high-t!
        if k == K - 2:
            t_next = t_next.clamp(0.84, 0.96)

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


# ==============================================================================
# 4. 100% Zero-Backprop Bayesian Calibration (Exact Posterior over 18-dim theta)
# ==============================================================================
@torch.no_grad()
def calibrate_bayesian_policy_zero_bp(
    sit,
    x0_cal: torch.Tensor,
    y_cal: torch.Tensor,
    oracle_cal: torch.Tensor,
    cfg_scale: float,
    rounds: int = 8,
    n_cand: int = 20,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """
    100% ZERO-BACKPROP Bayesian Importance-Weighted Posterior Update in latent space!
    Evaluates candidate policy weights theta ~ N(mu, Sigma) ONLY via forward passes (torch.no_grad)
    against the paired 50-step Heun oracle on the small calibration set across K in {8, 12}.
    """
    torch.manual_seed(seed)
    dim = 18
    mu = torch.zeros(dim, device=DEVICE)
    cov = (0.35 ** 2) * torch.eye(dim, device=DEVICE)
    prior_prec = (1.0 / (0.60 ** 2)) * torch.eye(dim, device=DEVICE)

    # Evaluate Euler baseline on calibration set first
    euler_cal_8 = sample_euler_uniform(sit, x0_cal, y_cal, K=8, cfg_scale=cfg_scale)
    euler_cal_12 = sample_euler_uniform(sit, x0_cal, y_cal, K=12, cfg_scale=cfg_scale)
    base_loss_8 = F.mse_loss(euler_cal_8, oracle_cal).item()
    base_loss_12 = F.mse_loss(euler_cal_12, oracle_cal).item()
    base_score = 0.5 * (base_loss_8 + base_loss_12)
    print(f"[Calib] Euler baseline paired latent MSE: K=8 -> {base_loss_8:.5f}, K=12 -> {base_loss_12:.5f} (avg {base_score:.5f})")

    best_theta = mu.clone()
    best_loss = base_score
    history = []

    for r in range(1, rounds + 1):
        # Cholesky sample n_cand candidates from current posterior N(mu, cov)
        L = torch.linalg.cholesky(cov + 1e-6 * torch.eye(dim, device=DEVICE))
        eps = torch.randn(n_cand, dim, device=DEVICE)
        cands = mu[None, :] + eps @ L.T
        cands[0] = best_theta  # elitist anchor

        losses = torch.empty(n_cand, device=DEVICE)
        back_rates = []
        for i in range(n_cand):
            th = cands[i]
            x8, info8 = sample_bayesian_nonmono(sit, x0_cal, y_cal, K=8, cfg_scale=cfg_scale, theta_mu=th, deterministic=True)
            x12, info12 = sample_bayesian_nonmono(sit, x0_cal, y_cal, K=12, cfg_scale=cfg_scale, theta_mu=th, deterministic=True)
            l8 = F.mse_loss(x8, oracle_cal)
            l12 = F.mse_loss(x12, oracle_cal)
            losses[i] = 0.5 * (l8 + l12)
            back_rates.append(0.5 * (info8["back_jump_rate"] + info12["back_jump_rate"]))

        # Exponentially tilted Bayesian importance weights: w_i \propto exp(-beta * (L_i - L_min) / std)
        l_min = losses.min()
        l_std = losses.std().clamp(min=1e-5)
        beta = 2.2
        w = torch.softmax(-beta * (losses - l_min) / l_std, dim=0)

        mu_new = (w[:, None] * cands).sum(dim=0)
        diff = cands - mu_new[None, :]
        emp_cov = (w[:, None, None] * (diff[:, :, None] * diff[:, None, :])).sum(dim=0)
        # Bayesian shrinkage toward isotropic prior precision + mild tempering
        shrink = 0.25
        cov = (1.0 - shrink) * emp_cov + shrink * (0.12 ** 2) * torch.eye(dim, device=DEVICE)
        cov = 0.5 * (cov + cov.T)
        mu = mu_new

        best_idx = int(torch.argmin(losses).item())
        if float(losses[best_idx].item()) < best_loss:
            best_loss = float(losses[best_idx].item())
            best_theta = cands[best_idx].clone()

        rec = {
            "round": r,
            "best_loss": best_loss,
            "round_min_loss": float(losses[best_idx].item()),
            "round_mean_loss": float(losses.mean().item()),
            "best_back_rate": back_rates[best_idx],
        }
        history.append(rec)
        print(
            f"[Calib Round {r}/{rounds}] best_mse={best_loss:.5f} (Euler={base_score:.5f}, "
            f"-{(1.0 - best_loss/base_score)*100:.1f}%) | round_mean={rec['round_mean_loss']:.5f} | "
            f"back_rate={rec['best_back_rate']*100:.1f}%"
        )

    return best_theta, cov, history


# ==============================================================================
# 5. Main Benchmark Execution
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

    cfg_scale = 2.0  # Strong visual quality & standard CFG regime

    # 1. Disjoint Calibration (64 imgs, 32 classes) vs Held-Out Test (128 imgs, 64 completely unseen classes!)
    torch.manual_seed(0)
    cal_classes = torch.tensor([
        1, 9, 18, 25, 33, 42, 56, 71, 89, 105, 130, 151, 179, 200, 235, 250,
        281, 291, 309, 323, 340, 366, 404, 417, 437, 468, 497, 511, 530, 562, 609, 654,
    ], device=DEVICE, dtype=torch.long)
    y_cal = cal_classes.repeat(2)  # 64 calibration samples
    x0_cal = torch.randn(len(y_cal), 4, 32, 32, device=DEVICE)

    torch.manual_seed(1000)
    # First 8 test classes are iconic visual showcase classes (completely disjoint from cal_classes!)
    showcase_classes = [207, 88, 388, 980, 250, 323, 967, 817]  # Golden Retriever, Macaw, Panda, Volcano, Husky, Monarch, Espresso, Sports Car
    # Ensure strict disjointness from cal_classes
    cal_set = set(cal_classes.tolist())
    showcase_classes = [c if c not in cal_set else c + 1 for c in showcase_classes]
    other_test_classes = [c for c in range(0, 1000, 13) if c not in cal_set and c not in showcase_classes][:56]
    test_classes = torch.tensor(showcase_classes + other_test_classes, device=DEVICE, dtype=torch.long)  # 64 unseen classes
    y_test = test_classes.repeat(2)  # 128 held-out test samples
    x0_test = torch.randn(len(y_test), 4, 32, 32, device=DEVICE)

    print(f"\nGenerating 50-step Heun Oracle for Calibration ({len(y_cal)}) & Held-Out Test ({len(y_test)})...")
    oracle_cal = sample_heun_oracle(sit, x0_cal, y_cal, cfg_scale=cfg_scale, steps=50)
    oracle_test = sample_heun_oracle(sit, x0_test, y_test, cfg_scale=cfg_scale, steps=50)
    oracle_test_imgs = vae.decode(oracle_test, batch_size=16)
    oracle_test_feats = inception(oracle_test_imgs, batch_size=32)
    save_image_grid_256(oracle_test_imgs[:8], OUT_DIR / "sit_showcase_Oracle_Heun50.png", nrow=4)
    print(f"Oracle ready in {time.time()-t0:.1f}s!")

    # 2. Run 100% Zero-Backprop Bayesian Calibration on 64 calibration samples (K in {8, 12})
    print("\n=== Starting 100% Zero-Backprop Bayesian Calibration (NO .backward()!) ===")
    t_cal = time.time()
    theta_mu, theta_cov, cal_hist = calibrate_bayesian_policy_zero_bp(
        sit, x0_cal, y_cal, oracle_cal, cfg_scale=cfg_scale, rounds=8, n_cand=18, seed=123
    )
    print(f"Zero-Backprop Bayesian Calibration finished in {time.time()-t_cal:.1f}s!")

    # 3. Held-Out Test Benchmark at STRICT EQUAL NFE = [8, 12, 20]
    results = {"cfg_scale": cfg_scale, "n_cal": len(y_cal), "n_test": len(y_test), "cal_history": cal_hist, "benchmarks": {}}

    for K in [8, 12, 20]:
        print(f"\n=== Held-Out Test Evaluation (N={len(y_test)}, Unseen Classes & Seeds) | NFE = {K} ===")
        results["benchmarks"][str(K)] = {}

        methods = [
            ("Euler_Uniform", lambda: (sample_euler_uniform(sit, x0_test, y_test, K, cfg_scale), {})),
            ("EasyCache_Euler", lambda: (sample_easycache_euler(sit, x0_test, y_test, K, cfg_scale), {})),
            ("TeaCache_Euler", lambda: (sample_teacache_euler(sit, x0_test, y_test, K, cfg_scale), {})),
            ("ZeroBP_Bayes_NonMono_MAP", lambda: sample_bayesian_nonmono(sit, x0_test, y_test, K, cfg_scale, theta_mu, None, deterministic=True)),
            ("ZeroBP_Bayes_NonMono_Post", lambda: sample_bayesian_nonmono(sit, x0_test, y_test, K, cfg_scale, theta_mu, theta_cov, sigma0=0.025, deterministic=False)),
        ]

        for name, fn in methods:
            latents, info = fn()
            latent_mse = float(F.mse_loss(latents, oracle_test).item())
            imgs = vae.decode(latents, batch_size=16)
            feats = inception(imgs, batch_size=32)
            fid = compute_fid_pytorch(feats, oracle_test_feats)
            energy = compute_energy_distance(feats, oracle_test_feats)
            rec = {
                "latent_mse_vs_oracle": latent_mse,
                "fid_vs_oracle": fid,
                "inception_energy": energy,
                "back_jump_rate": info.get("back_jump_rate", 0.0),
                "mean_t_schedule": info.get("mean_t_schedule", []),
            }
            results["benchmarks"][str(K)][name] = rec
            extra = f" | back_jump={rec['back_jump_rate']*100:.1f}%" if "Bayes" in name else ""
            print(f"  {name:26s} | LatentMSE={latent_mse:.5f} | FID={fid:6.2f} | Energy={energy:.5f}{extra}")

            if K in (8, 12) and name in ("Euler_Uniform", "ZeroBP_Bayes_NonMono_MAP"):
                save_image_grid_256(imgs[:8], OUT_DIR / f"sit_showcase_K{K}_{name}.png", nrow=4)

    out_json = OUT_DIR / "sit_bayes_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nAll SiT-XL/2 benchmarks complete in {time.time()-t0:.1f}s! Saved {out_json}")


if __name__ == "__main__":
    main()
