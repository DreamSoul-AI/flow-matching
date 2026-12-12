"""
Fast 45-second Exact Decomposition on 675M SiT-XL/2 (128 held-out unseen-class test images):
  Decomposes the Direct-FID Bayesian policy's gain into:
    1. Static Global Schedule (using the EXACT mean_t_schedule frozen identically across all 128 images)
    2. Per-Sample Dynamic Adaptation (full state-dependent policy using score_work_k & dt_prev)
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

from sit_models import load_sit_xl_2, load_sd_vae_decoder
from benchmark_sit_bayes import (
    InceptionFeatureExtractor,
    compute_fid_pytorch,
    compute_energy_distance,
    sit_v_cfg,
    sample_heun_oracle,
)

os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / ".tmp/torch_cache"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / ".tmp/sit_imagenet256_fid"


@torch.no_grad()
def sample_static_schedule(sit, x0: torch.Tensor, y: torch.Tensor, t_sched: list[float], cfg_scale: float) -> torch.Tensor:
    """Runs the EXACT static global schedule t_sched = [t_0, t_1, ..., t_{K-1}] identically for every image."""
    K = len(t_sched)
    x_cur = x0.clone()
    for k in range(K):
        t_cur = torch.full((x0.shape[0],), float(t_sched[k]), device=x0.device)
        v = sit_v_cfg(sit, x_cur, t_cur, y, cfg_scale)
        if k == K - 1:
            return x_cur + (1.0 - float(t_sched[k])) * v
        dt = float(t_sched[k + 1]) - float(t_sched[k])
        x_cur = x_cur + dt * v
    return x_cur


@torch.no_grad()
def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    res_path = OUT_DIR / "sit_direct_fid_results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))

    sit_path = REPO_ROOT / ".shared/models/modelscope/SiT-XL-2-256/SiT-XL-2-256.pt"
    vae_path = REPO_ROOT / ".shared/models/modelscope/sd-vae-ft-ema/diffusion_pytorch_model.safetensors"

    sit = load_sit_xl_2(sit_path, device=DEVICE, dtype=torch.bfloat16)
    vae = load_sd_vae_decoder(vae_path, device=DEVICE, dtype=torch.float16)
    inception = InceptionFeatureExtractor()

    cfg_scale = float(res["cfg_scale"])

    # Recreate exact same 128 held-out test set
    torch.manual_seed(0)
    cal_classes = torch.tensor([
        1, 9, 18, 25, 33, 42, 56, 71, 89, 105, 130, 151, 179, 200, 235, 250,
        281, 291, 309, 323, 340, 366, 404, 417, 437, 468, 497, 511, 530, 562, 609, 654,
    ], device=DEVICE, dtype=torch.long)
    cal_set = set(cal_classes.tolist())

    torch.manual_seed(1000)
    showcase_classes = [c if c not in cal_set else c + 1 for c in [207, 88, 388, 980, 250, 323, 967, 817]]
    other_test_classes = [c for c in range(0, 1000, 13) if c not in cal_set and c not in showcase_classes][:56]
    test_classes = torch.tensor(showcase_classes + other_test_classes, device=DEVICE, dtype=torch.long)
    y_test = test_classes.repeat(2)
    x0_test = torch.randn(len(y_test), 4, 32, 32, device=DEVICE)

    oracle_test = sample_heun_oracle(sit, x0_test, y_test, cfg_scale=cfg_scale, steps=50)
    oracle_feats = inception(vae.decode(oracle_test, batch_size=32), batch_size=64)

    ablation = {}
    for K_str in ["8", "12", "20"]:
        print(f"\n=== Static Global Schedule vs Per-Sample Dynamic Policy | NFE = {K_str} ===")
        ablation[K_str] = {}
        euler_fid = res["benchmarks"][K_str]["Euler_Uniform"]["fid_vs_oracle"]
        print(f"  Euler_Uniform (baseline)           | FID={euler_fid:6.2f}")

        for key in ["ZeroBP_Bayes_Mono_FID", "ZeroBP_Bayes_NonMono_FID"]:
            dyn_rec = res["benchmarks"][K_str][key]
            t_sched = dyn_rec["mean_t_schedule"]
            lat_static = sample_static_schedule(sit, x0_test, y_test, t_sched, cfg_scale)
            mse_s = float(F.mse_loss(lat_static, oracle_test).item())
            feats_s = inception(vae.decode(lat_static, batch_size=32), batch_size=64)
            fid_s = compute_fid_pytorch(feats_s, oracle_feats)
            en_s = compute_energy_distance(feats_s, oracle_feats)

            dyn_fid = dyn_rec["fid_vs_oracle"]
            dyn_mse = dyn_rec["latent_mse_vs_oracle"]
            ablation[K_str][key] = {
                "dynamic_fid": dyn_fid,
                "static_mean_fid": fid_s,
                "per_sample_gain_fid": fid_s - dyn_fid,  # >0 means per-sample dynamic beats static!
                "static_gain_vs_euler_fid": euler_fid - fid_s,
                "dynamic_mse": dyn_mse,
                "static_mean_mse": mse_s,
                "static_mean_energy": en_s,
                "mean_t_schedule": [round(t, 4) for t in t_sched],
            }
            print(f"  {key:26s} Dynamic | FID={dyn_fid:6.2f} | MSE={dyn_mse:.5f}")
            print(f"  {key:26s} Static  | FID={fid_s:6.2f} | MSE={mse_s:.5f} | Per-sample delta={fid_s - dyn_fid:+.2f} FID")
            print(f"    mean_t_schedule: {[round(t, 3) for t in t_sched]}")

    out_path = OUT_DIR / "static_vs_dynamic_ablation.json"
    out_path.write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    print(f"\nAblation finished in {time.time()-t0:.1f}s! Saved {out_path}")


if __name__ == "__main__":
    main()
