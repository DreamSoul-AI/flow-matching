# Synthetic 2D progress calibration

[终点监督低步数复测](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 终点监督低步数复测/README.md>) · 生成主干直接训练预测配对 x₁，低步数基准拒绝旧速度权重。

[双时间模型训练与指标](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 双时间模型训练/README.md>)

[六分布生成质量 MMD² 复评](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 六分布MMD复评/README.md>)

[六分布基准与算法说明](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 多分布双时间基准/README.md>) · [Ring 单步回放](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 多分布双时间基准/Ring.html>)

[Ring dual-time CPU pilot](ring_joint.py) separates the current velocity query from the next integration time. See the [protocol and results](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 Ring 双时间试验.md>).

[diagnose_progress.py](diagnose_progress.py) compares local displacements at matched Euler states. The time head is trained by cross-entropy. Terminal refinement is a control. See the [protocol](<../../docs/研究计划 Research Plan 研究流水线.md>) and [run record](<../../docs/记录 Records/运行记录 Run Record/2026-12-13 逐步校准与真实参考评测.md>).

## Earlier zero-backprop policy study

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
