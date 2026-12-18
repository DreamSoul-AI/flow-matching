# SiT-XL/2 (ImageNet 256×256) Flow Matching Studies

[250 步配对与 KID 快筛](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 同步数校准与快速评测.md>) · [Sampler](compare_progress.py) · [KID](quick_kid.py) · [Precision check](check_time_precision.py)

## Real ImageNet 256 evaluation

Run [sample_imagenet.py](sample_imagenet.py) and [evaluate_imagenet.py](evaluate_imagenet.py) in separate environments as described in the [run record](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 逐步校准与真实参考评测.md>). Only a balanced 50,000-image run uses the 50k metric. Small runs are pipeline checks.

## Historical teacher comparisons

All FIDs below compare against SiT Heun outputs in torchvision features, including the restoration examples. The historical JSON field `fid` means `fid_vs_heun50`. These scores cannot be compared with real ImageNet FID. The calibrated AB2 grid is monotonic.

Historical experiments on pretrained **NYU SiT-XL/2 (675M)** + **SD-VAE-ft-EMA** (downloaded via ModelScope into `.shared/models/modelscope/`).

## Scripts
- `sit_models.py`: Exact `strict=True` PyTorch loader for `SiT-XL-2-256.pt` and `sd-vae-ft-ema` (no `timm`/`diffusers`/`numpy` required).
- `benchmark_sit_bayes.py`: Zero-Backprop Bayesian time-policy calibration (Paired Latent MSE) vs `Euler`, `EasyCache`, `TeaCache` (`NFE = 8, 12, 20`).
- `benchmark_sit_fid_calib.py`: Direct black-box **256×256 Inception-v3 FID** Zero-Backprop calibration comparing `Monotonic` vs `Non-Monotonic` policies.
- `ablate_static_vs_dynamic.py`: Exact decomposition of static global schedule vs per-sample dynamic adaptation.
- `benchmark_sota_baselines.py`: 11-method equal-NFE SOTA baseline suite (`Euler`, `TimeShift s=2,3`, `Heun`, `AB2 / Flow-DPM-Solver-2M`, `TaylorSeer 2nd`, `Fresh-Noise Restart`, and `ZeroBP_Bayes_AB2_FID`).
- `probe_latent_time_inference.py`: First-principles diagnostic probe of state–time mismatch along few-step ODE trajectories.
- `run_sit_time_posterior.py`: Generic 2.35M supervised time-posterior head $q_\phi(T \mid x)$ for zero-shot unseen-class time inference (`MAE = 0.0076–0.038`), generation self-refinement, and blind unknown-noise restoration (`FID 347.28 → 35.41` matching known-$t$ oracle `35.33`).

## FID vs Heun50 (`N = 128` images from 64 classes, `cfg = 2.0`, 50-Step Heun Oracle)

| Method | `NFE = 8` FID ↓ | `NFE = 12` FID ↓ | `NFE = 20` FID ↓ |
| :--- | :---: | :---: | :---: |
| `Euler_Uniform` | 89.54 | 76.95 | 58.26 |
| `Euler_TimeShift_s2` | 85.53 | 63.98 | 45.26 |
| `TaylorSeer_2nd_s2` | 64.41 | 50.46 | 34.28 |
| `Heun_2ndOrder` | 107.20 | 76.14 | 53.62 |
| `AB2_Uniform` (Flow-DPM-2M) | 74.84 | 55.58 | 39.53 |
| `AB2_TimeShift_s2` | 48.07 | 32.21 | 16.82 |
| `AB2_TimeShift_s3` | 40.08 | 25.79 | **10.10** |
| `Restart_FreshNoise_AB2` | 83.58 | 77.20 | 64.17 |
| **`ZeroBP_Bayes_AB2_FID`** | **37.93** | **24.96** | 12.23 |

- **Blind Unknown-Noise Restoration (6 NFE, 64 unseen classes)**: At unknown `t = 0.60`, `Blind_qPhi` infers `0.594` automatically and restores `FID 347.28 → 35.41` (matching `Known_t_Oracle = 35.33` vs `Fixed(0.70) = 78.78`).

## End-to-end predict-t FID vs Heun50 (N=256, 64 unseen classes, cfg=2.0)

| Method | NFE=8 | NFE=12 | NFE=20 |
| :--- | :---: | :---: | :---: |
| Euler_Uniform | 62.30 | 51.43 | 40.56 |
| AB2_TimeShift_s3 | 28.35 | 16.49 | 6.57 |
| PredictT_Euler_Query | 63.31 | 53.27 | 42.71 |
| PredictT_Euler_ClockFree | 62.82 | 53.38 | 44.64 |
| PredictT_AB2_ClockFree | 52.10 | 42.17 | 31.65 |
| PredictT_AB2_Shift3_Query | 34.20 | 26.78 | 24.70 |

[Historical JSON](predict_t_e2e_fid_results.json) retains the old field names. [New teacher runs](run_predict_t_e2e_fid.py) write `predict_t_e2e_heun50_v2.json` with `fid_vs_heun50`.
