"""
Real 675M SiT-XL/2 (ImageNet 256x256) Verification of Generic Time-Posterior Head q_phi(T | x):
  ZERO FFT, ZERO heuristics, ZERO HPO, ZERO backbone retraining!

  1. Train a tiny (~1.2M param) 100% generic ConvNet q_phi(T | x) -> 101 time bins
     on 512 latents from 256 training classes (100% disjoint from 64 held-out test classes!).
  2. Verify zero-shot unseen-class T_MAP(x) inversion accuracy across t in [0.10, 0.95].
  3. Test 1 — Generation Self-Refinement at STRICT EQUAL NFE = [8, 12, 20]:
       Euler / AB2 / AB2_TimeShift_s3  vs  + Generic TimeRefine (last 1 or 2 NFE)
  4. Test 2 — Real 256x256 Blind Restoration (NO knowledge of degradation level!):
       (a) Blind Unknown Noise (true_t = 0.65, 0.80) vs Known-t Oracle
       (b) Weak-Generator Blurry Output Refinement (4-step Euler -> infer T_MAP -> 4-step refine)
       (c) Non-Gaussian Block Mosaic Restoration (2x2 latent block mosaic -> infer T_MAP -> refine)
  5. Save crisp 256x256 side-by-side visual showcase PNGs!
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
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
from benchmark_sota_baselines import make_time_shift_grid, sample_euler_grid, sample_ab2_grid

os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / ".tmp/torch_cache"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / ".tmp/sit_time_posterior_head"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. Tiny Generic Latent Time-Posterior Head q_phi(T | x) (~1.2M params)
# ==============================================================================
class ConvResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, stride=stride) if (in_ch != out_ch or stride != 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class LatentTimePosteriorHead(nn.Module):
    """
    100% generic supervised time-posterior classifier q_phi(T | x):
      Input:  x (B, 4, 32, 32)
      Output: logits over 101 discrete time bins t in [0.00, 0.01, ..., 1.00]
    Uses multi-scale mean + std pooling so it captures both local smoothness and global variance
    without ANY hand-crafted FFT/image heuristics!
    """
    def __init__(self, n_bins: int = 101):
        super().__init__()
        self.stem = nn.Conv2d(4, 64, 3, padding=1)
        self.b1 = ConvResBlock(64, 96, stride=1)   # 32x32
        self.b2 = ConvResBlock(96, 128, stride=2)  # 16x16
        self.b3 = ConvResBlock(128, 192, stride=2) # 8x8
        self.b4 = ConvResBlock(192, 256, stride=2) # 4x4
        # Concatenate spatial mean & std from multiple scales (96+128+256)*2 = 960
        self.head = nn.Sequential(
            nn.Linear((96 + 128 + 256) * 2, 256),
            nn.SiLU(),
            nn.Linear(256, n_bins),
        )

    @staticmethod
    def _pool_mean_std(h: torch.Tensor) -> torch.Tensor:
        m = h.mean(dim=(2, 3))
        s = h.var(dim=(2, 3), unbiased=False).clamp(min=1e-6).sqrt()
        return torch.cat([m, s], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x))
        h1 = self.b1(h)
        h2 = self.b2(h1)
        h3 = self.b3(h2)
        h4 = self.b4(h3)
        feat = torch.cat([self._pool_mean_std(h1), self._pool_mean_std(h2), self._pool_mean_std(h4)], dim=-1)
        return self.head(feat)


def train_latent_time_head(x1_train: torch.Tensor, steps: int = 2500, batch_size: int = 128) -> LatentTimePosteriorHead:
    torch.manual_seed(42)
    head = LatentTimePosteriorHead(n_bins=101).to(DEVICE)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"Training generic LatentTimePosteriorHead ({n_params/1e6:.2f}M params) on {len(x1_train)} latents...")
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    t_bins = torch.linspace(0.0, 1.0, 101, device=DEVICE)
    N = len(x1_train)
    t0 = time.time()

    head.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,), device=DEVICE)
        x1 = x1_train[idx]
        # Random horizontal flip augmentation in latent space
        flip = torch.rand(batch_size, 1, 1, 1, device=DEVICE) < 0.5
        x1 = torch.where(flip, torch.flip(x1, dims=[3]), x1)

        x0 = torch.randn_like(x1)
        t_idx = torch.randint(0, 101, (batch_size,), device=DEVICE)
        t = t_bins[t_idx][:, None, None, None]
        xt = (1.0 - t) * x0 + t * x1

        # Mild cosine LR
        lr = 2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = head(xt)
            loss = F.cross_entropy(logits, t_idx, label_smoothing=0.02)
        loss.backward()
        opt.step()

        if step in (500, 1500, steps):
            with torch.no_grad():
                pred_t = t_bins[torch.argmax(logits.float(), dim=1)]
                mae = (pred_t - t_bins[t_idx]).abs().mean().item()
            print(f"  [q_phi step {step:4d}/{steps}] ce_loss={loss.item():.3f} | train_MAE={mae:.4f} | elapsed={time.time()-t0:.1f}s")

    return head.eval()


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

    # 1. Strict Zero-Leakage Class Split: 64 held-out test classes vs 256 disjoint training classes!
    showcase_classes = [207, 88, 388, 980, 250, 323, 967, 817]  # Golden Retriever, Macaw, Panda, Volcano, Husky, Monarch, Espresso, Sports Car
    other_test = [c for c in range(0, 1000, 15) if c not in showcase_classes][:56]
    test_classes_list = showcase_classes + other_test  # 64 unseen classes
    test_set = set(test_classes_list)

    train_classes_list = [c for c in range(1000) if c not in test_set][::3][:256]  # 256 disjoint classes!
    y_train = torch.tensor(train_classes_list, device=DEVICE, dtype=torch.long).repeat(2)  # 512 training latents
    torch.manual_seed(12345)
    x0_train = torch.randn(len(y_train), 4, 32, 32, device=DEVICE)

    y_test = torch.tensor(test_classes_list, device=DEVICE, dtype=torch.long).repeat(2)  # 128 held-out test latents
    torch.manual_seed(1000)
    x0_test = torch.randn(len(y_test), 4, 32, 32, device=DEVICE)

    with torch.no_grad():
        print(f"Generating 512 training latents (256 disjoint classes, 25-step AB2_s3)...")
        x1_train = sample_ab2_grid(sit, x0_train, y_train, make_time_shift_grid(25, 3.0), cfg_scale)
        print(f"Generating 128 held-out test 50-step Heun Oracle latents (64 unseen classes)...")
        oracle_test = sample_heun_oracle(sit, x0_test, y_test, cfg_scale=cfg_scale, steps=50)
        oracle_test_imgs = vae.decode(oracle_test, batch_size=32)
        oracle_test_feats = inception(oracle_test_imgs, batch_size=64)
        save_image_grid_256(oracle_test_imgs[:8], OUT_DIR / "sit_qphi_Oracle_Heun50.png", nrow=4)
        print(f"Latents ready in {time.time()-t0:.1f}s!")

    # 2. Train 100% generic q_phi(T | x)
    q_phi = train_latent_time_head(x1_train, steps=2500, batch_size=128)
    torch.save(q_phi.state_dict(), OUT_DIR / "q_phi_sit_latent.pt")

    t_bins = torch.linspace(0.0, 1.0, 101, device=DEVICE)

    @torch.no_grad()
    def infer_t_map(x: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, len(x), 64):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = q_phi(x[i:i + 64])
            outs.append(t_bins[torch.argmax(logits.float(), dim=1)])
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def eval_all():
        # --- Part A: Zero-Shot Unseen-Class T_MAP Inversion Accuracy ---
        print("\n=== PART 1: Zero-Shot Unseen-Class T_MAP(x) Accuracy (64 Unseen Classes!) ===")
        acc_report = {}
        for t_true in [0.10, 0.30, 0.50, 0.70, 0.85, 0.95]:
            torch.manual_seed(int(t_true * 1000))
            xt = (1.0 - t_true) * torch.randn_like(oracle_test) + t_true * oracle_test
            t_hat = infer_t_map(xt)
            mae = float((t_hat - t_true).abs().mean().item())
            std = float(t_hat.std().item())
            acc_report[str(t_true)] = {"mean": round(float(t_hat.mean().item()), 4), "std": round(std, 4), "mae": round(mae, 4)}
            print(f"  True t={t_true:.2f} -> q_phi T_MAP={t_hat.mean().item():.4f} ± {std:.4f} (MAE={mae:.4f})")

        # --- Part B: Generic Generation Self-Refinement at STRICT EQUAL NFE = [8, 12, 20] ---
        def sample_generic_refine(K: int, base: str, shift: float, n_refine: int) -> tuple[torch.Tensor, float]:
            K1 = K - n_refine
            if base == "euler":
                x = sample_euler_grid(sit, x0_test, y_test, make_time_shift_grid(K1, shift), cfg_scale)
            else:
                x = sample_ab2_grid(sit, x0_test, y_test, make_time_shift_grid(K1, shift), cfg_scale)
            t_inferred_first = infer_t_map(x).clamp(0.05, 0.99)
            first_mean = float(t_inferred_first.mean().item())
            for r in range(n_refine):
                t_hat = t_inferred_first if r == 0 else infer_t_map(x).clamp(0.05, 0.99)
                v = sit_v_cfg(sit, x, t_hat, y_test, cfg_scale)
                frac = 0.65 if r < n_refine - 1 else 1.0
                x = x + (frac * (1.0 - t_hat))[:, None, None, None] * v
            return x, first_mean

        gen_report = {}
        for K in [8, 12, 20]:
            print(f"\n=== PART 2: 256x256 Generation Self-Refinement | STRICT EQUAL NFE = {K} ===")
            gen_report[str(K)] = {}
            tests = [
                ("Euler_Uniform", lambda: (sample_euler_grid(sit, x0_test, y_test, make_time_shift_grid(K, 1.0), cfg_scale), 1.0)),
                ("Euler_GenericRefine_r2", lambda: sample_generic_refine(K, "euler", 1.0, 2)),
                ("AB2_Uniform", lambda: (sample_ab2_grid(sit, x0_test, y_test, make_time_shift_grid(K, 1.0), cfg_scale), 1.0)),
                ("AB2_GenericRefine_r2", lambda: sample_generic_refine(K, "ab2", 1.0, 2)),
                ("AB2_TimeShift_s3", lambda: (sample_ab2_grid(sit, x0_test, y_test, make_time_shift_grid(K, 3.0), cfg_scale), 1.0)),
                ("AB2_s3_GenericRefine_r1", lambda: sample_generic_refine(K, "ab2", 3.0, 1)),
                ("AB2_s3_GenericRefine_r2", lambda: sample_generic_refine(K, "ab2", 3.0, 2)),
            ]
            for name, fn in tests:
                lat, t_inf = fn()
                mse = float(F.mse_loss(lat, oracle_test).item())
                imgs = vae.decode(lat, batch_size=32)
                feats = inception(imgs, batch_size=64)
                fid = compute_fid_pytorch(feats, oracle_test_feats)
                en = compute_energy_distance(feats, oracle_test_feats)
                gen_report[str(K)][name] = {"fid": round(fid, 2), "energy": round(en, 5), "latent_mse": round(mse, 5), "inferred_t_after_phase1": round(t_inf, 3)}
                extra = f" | T_MAP(x_ph1)={t_inf:.3f}" if "Refine" in name else ""
                print(f"  {name:24s} | FID={fid:6.2f} | Energy={en:.5f} | LatentMSE={mse:.5f}{extra}")

        # --- Part C: Real 256x256 Blind Restoration (Unknown Noise, Weak-Gen Blurry, & Block Mosaic!) ---
        print("\n=== PART 3: Real 256x256 Blind Restoration (NO knowledge of degradation level!) ===")
        blind_report = {}

        def restore_ab2_from_t(x_in: torch.Tensor, t_start: torch.Tensor, steps: int = 6) -> torch.Tensor:
            """Per-image adaptive starting time t_start -> 1.0 in `steps` AB2 steps!"""
            x = x_in.clone()
            t_cur = t_start.clone().clamp(0.02, 0.99)
            prev_v = None
            prev_h = None
            for s in range(steps):
                h = (1.0 - t_cur) / float(steps - s)  # (N,)
                v = sit_v_cfg(sit, x, t_cur, y_test, cfg_scale)
                if prev_v is None:
                    x = x + h[:, None, None, None] * v
                else:
                    coeff = (h / (2.0 * prev_h.clamp(min=1e-4))).clamp(0.0, 1.5)[:, None, None, None]
                    x = x + h[:, None, None, None] * (v + coeff * (v - prev_v))
                prev_v, prev_h = v, h
                t_cur = (t_cur + h).clamp(0.0, 1.0)
            return x

        # (a) Blind Unknown Noise (true_t = 0.60, 0.80)
        for true_t in [0.60, 0.80]:
            torch.manual_seed(int(true_t * 10000))
            x_noisy = (1.0 - true_t) * torch.randn_like(oracle_test) + true_t * oracle_test
            t_inf = infer_t_map(x_noisy)
            x_fixed = restore_ab2_from_t(x_noisy, torch.full((len(x_noisy),), 0.70, device=DEVICE), steps=6)
            x_blind = restore_ab2_from_t(x_noisy, t_inf, steps=6)
            x_known = restore_ab2_from_t(x_noisy, torch.full((len(x_noisy),), true_t, device=DEVICE), steps=6)

            f_noisy = compute_fid_pytorch(inception(vae.decode(x_noisy, 32), 64), oracle_test_feats)
            f_fixed = compute_fid_pytorch(inception(vae.decode(x_fixed, 32), 64), oracle_test_feats)
            f_blind = compute_fid_pytorch(inception(vae.decode(x_blind, 32), 64), oracle_test_feats)
            f_known = compute_fid_pytorch(inception(vae.decode(x_known, 32), 64), oracle_test_feats)
            blind_report[f"gaussian_t={true_t}"] = {
                "inferred_t_mean": round(float(t_inf.mean().item()), 4),
                "noisy_fid": round(f_noisy, 2),
                "fixed_t070_fid": round(f_fixed, 2),
                "blind_qPhi_fid": round(f_blind, 2),
                "known_t_oracle_fid": round(f_known, 2),
            }
            print(f"  [Blind Noise t={true_t:.2f}, inferred={t_inf.mean().item():.3f}] Noisy={f_noisy:6.2f} | Fixed(0.70)={f_fixed:6.2f} | Blind_qPhi={f_blind:6.2f} | Known_t_Oracle={f_known:6.2f}")
            if true_t == 0.60:
                save_image_grid_256(vae.decode(x_noisy[:8], 8), OUT_DIR / "blind_noise060_Input.png", nrow=4)
                save_image_grid_256(vae.decode(x_blind[:8], 8), OUT_DIR / "blind_noise060_Restored_qPhi.png", nrow=4)

        # (b) Weak-Generator Blurry Output Refinement (4-step Euler -> infer T_MAP -> 4-step AB2 refine)
        x_weak4 = sample_euler_grid(sit, x0_test, y_test, make_time_shift_grid(4, 1.0), cfg_scale)
        t_weak = infer_t_map(x_weak4)
        x_weak_ref = restore_ab2_from_t(x_weak4, t_weak, steps=4)
        f_weak = compute_fid_pytorch(inception(vae.decode(x_weak4, 32), 64), oracle_test_feats)
        f_weak_ref = compute_fid_pytorch(inception(vae.decode(x_weak_ref, 32), 64), oracle_test_feats)
        blind_report["weak_4step_euler_refine"] = {"inferred_t_mean": round(float(t_weak.mean().item()), 4), "weak4_fid": round(f_weak, 2), "refined_plus4_fid": round(f_weak_ref, 2)}
        print(f"  [Weak 4-step Euler -> +4 Refine, inferred={t_weak.mean().item():.3f}] Weak4={f_weak:6.2f} -> Refined={f_weak_ref:6.2f}")
        save_image_grid_256(vae.decode(x_weak4[:8], 8), OUT_DIR / "weak4_Input.png", nrow=4)
        save_image_grid_256(vae.decode(x_weak_ref[:8], 8), OUT_DIR / "weak4_Refined_qPhi.png", nrow=4)

        # (c) Non-Gaussian 2x2 Block Mosaic in Latent Space (simulating coarse pixelation / mosaic!)
        x_mosaic = F.interpolate(F.avg_pool2d(oracle_test, kernel_size=2, stride=2), scale_factor=2.0, mode="nearest")
        t_mos = infer_t_map(x_mosaic)
        x_mos_ref = restore_ab2_from_t(x_mosaic, t_mos, steps=6)
        f_mos = compute_fid_pytorch(inception(vae.decode(x_mosaic, 32), 64), oracle_test_feats)
        f_mos_ref = compute_fid_pytorch(inception(vae.decode(x_mos_ref, 32), 64), oracle_test_feats)
        blind_report["block_mosaic_2x2"] = {"inferred_t_mean": round(float(t_mos.mean().item()), 4), "mosaic_fid": round(f_mos, 2), "restored_fid": round(f_mos_ref, 2)}
        print(f"  [2x2 Latent Mosaic -> 6-step Restore, inferred={t_mos.mean().item():.3f}] Mosaic={f_mos:6.2f} -> Restored={f_mos_ref:6.2f}")
        save_image_grid_256(vae.decode(x_mosaic[:8], 8), OUT_DIR / "mosaic_Input.png", nrow=4)
        save_image_grid_256(vae.decode(x_mos_ref[:8], 8), OUT_DIR / "mosaic_Restored_qPhi.png", nrow=4)

        out_json = OUT_DIR / "sit_time_posterior_results.json"
        out_json.write_text(json.dumps({"t_accuracy": acc_report, "generation": gen_report, "blind_restoration": blind_report}, indent=2), encoding="utf-8")
        print(f"\nAll SiT-XL/2 q_phi experiments complete in {time.time()-t0:.1f}s! Saved {out_json}")

    eval_all()


if __name__ == "__main__":
    main()
