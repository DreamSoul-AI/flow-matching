# Synthetic 2D Zero-Backprop Bayesian Non-Monotonic Random-$t$ Study

Self-contained 2D validation study for **Single-Chain Zero-Backprop Bayesian Non-Monotonic Random-$t$ Time Policy** on Optimal Transport Flow Matching.

## Method Summary
- **Single-chain, zero $x$-noise, zero wasted NFE**: Forward steps ($t_{\text{next}} \ge t_{\text{cur}}$) use exact ODE Euler; backward jumps ($t_{\text{next}} < t_{\text{cur}}$) use anchored-$x_0$ convex re-interpolation $x_{t_{\text{next}}} = (1 - t_{\text{next}}) x_0 + t_{\text{next}} \hat{x}_1$.
- **6 dimension-free features**: `[t_k, s_k, u_k, log(K/12), dt_prev, score_work_k]` → 18-dim basis $\psi(z_k)$ → Bayesian posterior $\mathcal{N}(\mu_\theta, \Sigma_\theta)$ over policy weights.
- **100% Zero-Backprop calibration**: Calibrated strictly in `torch.no_grad()` on `Two-Rings` (`K ∈ {8, 12, 16}`), then evaluated zero-shot on unseen `Ring` and `8-Gaussians` across `K ∈ {8, 12, 20}` against `Euler_Uniform`, `EasyCache_Euler`, and `TeaCache_Euler`.

## Run
```powershell
python studies/synthetic_2d_bayes/run_zero_backprop_bayesian_calib.py
python studies/synthetic_2d_bayes/run_feature_selection.py
```

Recorded baseline results are saved in `zero_bp_bayesian_results.json`.
