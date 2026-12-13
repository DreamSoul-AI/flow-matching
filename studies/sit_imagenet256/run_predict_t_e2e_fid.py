"""
Heun50 teacher-relative FID Benchmark of `predict-t` (q_phi(T | x)) on 675M SiT-XL/2 (ImageNet 256x256):
  From pure noise x0 -> clean image x1, STRICT EQUAL NFE = [8, 12, 20], N = 256 unseen-class images!

Simple, focused baselines:
  1. Euler_Uniform
  2. AB2_TimeShift_s3

Full End-to-End `predict-t` Samplers (reusing trained 2.35M q_phi_sit_latent.pt, ZERO nominal clock in AdaptiveStep!):
  3. PredictT_Euler_Query        (query v(x_k, t_hat) with t_hat = T_MAP(x_k), uniform dt = 1/K)
  4. PredictT_Euler_ClockFree    (100% CLOCK-FREE: t_hat = T_MAP(x_k), step dt = (1 - t_hat) / (K - k))
  5. PredictT_AB2_ClockFree      (100% CLOCK-FREE 2nd-order AB2: t_hat = T_MAP(x_k), h = (1 - t_hat) / (K - k))
  6. PredictT_AB2_Shift3_Query   (AB2_TimeShift_s3 step sizes + v queried at predicted t_hat = T_MAP(x_k))
"""

import json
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
from benchmark_sota_baselines import make_time_shift_grid, sample_euler_grid, sample_ab2_grid
from run_sit_time_posterior import LatentTimePosteriorHead

os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / ".tmp/torch_cache"))
# Fallback to existing cache if repo .tmp/torch_cache doesn't have Inception weights yet
if not (REPO_ROOT / ".tmp/torch_cache/hub/checkpoints/inception_v3_google-0cc3c7bd.pth").exists():
    alt_cache = Path(r"d:\workspaces\enmao.diao-workspace\.tmp\flow-matching-cifar10\torch_cache")
    if alt_cache.exists():
        os.environ["TORCH_HOME"] = str(alt_cache)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / ".tmp/sit_predict_t_e2e"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sit_path = REPO_ROOT / ".shared/models/modelscope/SiT-XL-2-256/SiT-XL-2-256.pt"
    vae_path = REPO_ROOT / ".shared/models/modelscope/sd-vae-ft-ema/diffusion_pytorch_model.safetensors"
    qphi_path = REPO_ROOT / ".tmp/sit_time_posterior_head/q_phi_sit_latent.pt"

    print("Loading SiT-XL/2 (bf16), SD-VAE-ft-EMA (fp16), Inception-v3, and trained q_phi(T | x)...")
    sit = load_sit_xl_2(sit_path, device=DEVICE, dtype=torch.bfloat16)
    vae = load_sd_vae_decoder(vae_path, device=DEVICE, dtype=torch.float16)
    inception = InceptionFeatureExtractor()

    q_phi = LatentTimePosteriorHead(n_bins=101).to(DEVICE)
    q_phi.load_state_dict(torch.load(str(qphi_path), map_location="cpu", weights_only=True), strict=True)
    q_phi.eval()
    t_bins = torch.linspace(0.0, 1.0, 101, device=DEVICE)

    def predict_t_map(x: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, len(x), 64):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = q_phi(x[i:i + 64])
            outs.append(t_bins[torch.argmax(logits.float(), dim=1)])
        return torch.cat(outs, dim=0)

    cfg_scale = 2.0

    # 256 held-out test images (64 completely unseen classes x 4 seeds!)
    showcase_classes = [207, 88, 388, 980, 250, 323, 967, 817]
    other_test = [c for c in range(0, 1000, 15) if c not in showcase_classes][:56]
    test_classes = torch.tensor(showcase_classes + other_test, device=DEVICE, dtype=torch.long)  # 64 unseen classes
    y_test = test_classes.repeat(4)  # 256 images
    torch.manual_seed(2026)
    x0_test = torch.randn(len(y_test), 4, 32, 32, device=DEVICE)

    print(f"Generating 50-step Heun Oracle for N={len(y_test)} unseen-class test images...")
    oracle_test = sample_heun_oracle(sit, x0_test, y_test, cfg_scale=cfg_scale, steps=50)
    oracle_imgs = vae.decode(oracle_test, batch_size=32)
    oracle_feats = inception(oracle_imgs, batch_size=64)
    save_image_grid_256(oracle_imgs[:8], OUT_DIR / "e2e_Oracle_Heun50.png", nrow=4)
    print(f"Oracle ready in {time.time()-t0:.1f}s!")

    # --- Full End-to-End `predict-t` Samplers ---
    def sample_predict_t_euler_query(K: int) -> tuple[torch.Tensor, dict]:
        x = x0_test.clone()
        dt = 1.0 / float(K)
        prev_t = torch.zeros(len(x), device=DEVICE)
        back_cnt, tot_cnt = 0, 0
        traj = [0.0]
        for k in range(K):
            if k == 0:
                t_hat = torch.zeros(len(x), device=DEVICE)
            else:
                t_hat = predict_t_map(x).clamp(0.01, 0.99)
                back_cnt += int((t_hat < prev_t).sum().item())
                tot_cnt += len(x)
                traj.append(round(float(t_hat.mean().item()), 3))
            prev_t = t_hat
            v = sit_v_cfg(sit, x, t_hat, y_test, cfg_scale)
            x = x + dt * v
        return x, {"back_t_rate": back_cnt / max(tot_cnt, 1), "mean_t_hat": traj}

    def sample_predict_t_clockfree(K: int, order: int = 1) -> tuple[torch.Tensor, dict]:
        """100% CLOCK-FREE sampling driven purely by t_hat = q_phi(T | x_k)!"""
        x = x0_test.clone()
        prev_t = torch.zeros(len(x), device=DEVICE)
        prev_v, prev_h = None, None
        back_cnt, tot_cnt = 0, 0
        traj = [0.0]
        for k in range(K):
            if k == 0:
                t_hat = torch.zeros(len(x), device=DEVICE)
            else:
                t_hat = predict_t_map(x).clamp(0.01, 0.99)
                back_cnt += int((t_hat < prev_t).sum().item())
                tot_cnt += len(x)
                traj.append(round(float(t_hat.mean().item()), 3))
            prev_t = t_hat
            rem = float(K - k)
            h = (1.0 - t_hat) / rem  # (N,)
            v = sit_v_cfg(sit, x, t_hat, y_test, cfg_scale)
            if order == 2 and prev_v is not None:
                coeff = (h / (2.0 * prev_h.clamp(min=1e-4))).clamp(0.0, 1.5)[:, None, None, None]
                x = x + h[:, None, None, None] * (v + coeff * (v - prev_v))
            else:
                x = x + h[:, None, None, None] * v
            prev_v, prev_h = v, h
        return x, {"back_t_rate": back_cnt / max(tot_cnt, 1), "mean_t_hat": traj}

    def sample_predict_t_ab2_shift3(K: int) -> tuple[torch.Tensor, dict]:
        ts = make_time_shift_grid(K, 3.0, device=DEVICE)
        x = x0_test.clone()
        prev_t = torch.zeros(len(x), device=DEVICE)
        prev_v, prev_h = None, None
        back_cnt, tot_cnt = 0, 0
        traj = [0.0]
        for k in range(K):
            h = float((ts[k + 1] - ts[k]).item())
            if k == 0:
                t_hat = torch.zeros(len(x), device=DEVICE)
            else:
                t_hat = predict_t_map(x).clamp(0.01, 0.99)
                back_cnt += int((t_hat < prev_t).sum().item())
                tot_cnt += len(x)
                traj.append(round(float(t_hat.mean().item()), 3))
            prev_t = t_hat
            v = sit_v_cfg(sit, x, t_hat, y_test, cfg_scale)
            if prev_v is None:
                x = x + h * v
            else:
                coeff = min(h / (2.0 * prev_h), 1.5)
                x = x + h * (v + coeff * (v - prev_v))
            prev_v, prev_h = v, h
        return x, {"back_t_rate": back_cnt / max(tot_cnt, 1), "mean_t_hat": traj}

    results = {"reference": "SiT_Heun50_torchvision", "n_test": len(y_test), "cfg_scale": cfg_scale, "benchmarks": {}}
    for K in [8, 12, 20]:
        print(f"\n=== FID vs Heun50 (N={len(y_test)}, 64 Unseen Classes) | NFE = {K} ===")
        results["benchmarks"][str(K)] = {}
        methods = [
            ("Euler_Uniform", lambda: (sample_euler_grid(sit, x0_test, y_test, make_time_shift_grid(K, 1.0), cfg_scale), {})),
            ("AB2_TimeShift_s3", lambda: (sample_ab2_grid(sit, x0_test, y_test, make_time_shift_grid(K, 3.0), cfg_scale), {})),
            ("PredictT_Euler_Query", lambda: sample_predict_t_euler_query(K)),
            ("PredictT_Euler_ClockFree", lambda: sample_predict_t_clockfree(K, order=1)),
            ("PredictT_AB2_ClockFree", lambda: sample_predict_t_clockfree(K, order=2)),
            ("PredictT_AB2_Shift3_Query", lambda: sample_predict_t_ab2_shift3(K)),
        ]
        for name, fn in methods:
            lat, info = fn()
            mse = float(F.mse_loss(lat, oracle_test).item())
            imgs = vae.decode(lat, batch_size=32)
            feats = inception(imgs, batch_size=64)
            fid = compute_fid_pytorch(feats, oracle_feats)
            en = compute_energy_distance(feats, oracle_feats)
            rec = {
                "fid_vs_heun50": round(fid, 2),
                "energy": round(en, 5),
                "latent_mse": round(mse, 5),
                "back_t_rate": round(info.get("back_t_rate", 0.0), 4),
                "mean_t_hat": info.get("mean_t_hat", []),
            }
            results["benchmarks"][str(K)][name] = rec
            extra = f" | back_t={rec['back_t_rate']*100:.1f}%" if "PredictT" in name else ""
            print(f"  {name:26s} | FID_vs_Heun50={fid:6.2f} | Energy={en:.5f} | LatentMSE={mse:.5f}{extra}")
            if K == 12 and name in ("Euler_Uniform", "AB2_TimeShift_s3", "PredictT_AB2_ClockFree", "PredictT_AB2_Shift3_Query"):
                save_image_grid_256(imgs[:8], OUT_DIR / f"e2e_K12_{name}.png", nrow=4)

    out_json = OUT_DIR / "predict_t_e2e_heun50_v2.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nEnd-to-end predict-t benchmark complete in {time.time()-t0:.1f}s! Saved {out_json}")


if __name__ == "__main__":
    main()
