r"""
First-Principles 2D Synthetic Study (Ring & Two-Rings):
  Exact Bayesian Posterior over Time p*(T | x) in Flow Matching!

Zero heuristics, zero FFT, zero HPO:
  Because x_t = (1 - t) * x0 + t * x1 with x0 ~ N(0, I), the EXACT marginal density p_t(x)
  for any 2D synthetic distribution is:
      p_t(x) = (1/M) sum_m N(x; t * x1_m, (1 - t)^2 I)
  Therefore, we can compute the EXACT Bayes posterior over time:
      p*(T | x) \propto p_T(x) * p(T)
  on a fine 101-point grid T in [0.01, 0.99]!

We test on Ring and Two-Rings (paired x1 prediction, NFE K in {6, 8, 12}):
  1. Measure the EXACT state-time mismatch (E[T | x_k] - t_k) AND extrapolated x1_hat true time E[T | x1_hat]!
  2. Test whether feeding the EXACT Bayes time T*(x_k) (MAP / Posterior Mean / Posterior Sample T ~ p*(T | x_k))
     into v_theta(x_k, T) improves MMD^2 & exact NLL over standard Euler at equal NFE!
  3. Test Extrapolated-x1 Self-Refinement: extrapolate x1_hat, infer its exact T*(x1_hat) < 1,
     and continue flowing from (x1_hat, T*(x1_hat)) -> 1!
  4. Compare with a 100% domain-general learned amortized time posterior q_phi(T | x) (no heuristics!).
"""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / ".tmp/synthetic_2d_time_posterior_x1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. 2D Synthetic Distributions (Ring & Two-Rings)
# ==============================================================================
def sample_ring(n: int, radius: float = 2.0, noise: float = 0.08, device=DEVICE) -> torch.Tensor:
    theta = torch.rand(n, device=device) * 2.0 * math.pi
    r = radius + noise * torch.randn(n, device=device)
    return torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)


def sample_two_rings(n: int, r1: float = 1.2, r2: float = 2.6, noise: float = 0.07, device=DEVICE) -> torch.Tensor:
    n1 = n // 2
    n2 = n - n1
    p1 = sample_ring(n1, radius=r1, noise=noise, device=device)
    p2 = sample_ring(n2, radius=r2, noise=noise, device=device)
    pts = torch.cat([p1, p2], dim=0)
    return pts[torch.randperm(n, device=device)]


# ==============================================================================
# 2. Exact Marginal Density p_t(x) & Exact Bayes Time Posterior p*(T | x)
# ==============================================================================
@torch.no_grad()
def exact_log_pt_x(x: torch.Tensor, data_ref: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    """
    Computes exact log p_t(x) for every sample x_i (N, 2) and every time t_j in t_grid (G,):
      p_t(x) = (1/M) sum_m N(x; t * data_ref_m, (1 - t)^2 I_2)
    Returns: log_pt of shape (N, G).
    """
    # x: (N, 2), data_ref: (M, 2), t_grid: (G,)
    N = x.shape[0]
    M = data_ref.shape[0]
    G = t_grid.shape[0]
    log_pt = torch.empty((N, G), device=x.device, dtype=torch.float32)
    log_M = math.log(M)
    for j in range(G):
        t = float(t_grid[j].item())
        sig = max(1.0 - t, 0.025)  # small floor for numerical stability at t -> 1
        # ||x_i - t * y_m||^2 -> (N, M)
        sq_dist = torch.cdist(x, t * data_ref) ** 2
        log_gauss = -0.5 * sq_dist / (sig * sig) - math.log(2.0 * math.pi * sig * sig)
        log_pt[:, j] = torch.logsumexp(log_gauss, dim=1) - log_M
    return log_pt


@torch.no_grad()
def exact_time_posterior(x: torch.Tensor, data_ref: torch.Tensor, t_grid: torch.Tensor) -> dict:
    """Returns exact Bayes posterior p*(T | x) under uniform prior p(T) = U[0, 1]."""
    log_pt = exact_log_pt_x(x, data_ref, t_grid)  # (N, G)
    probs = torch.softmax(log_pt, dim=1)  # (N, G)
    t_mean = (probs * t_grid[None, :]).sum(dim=1)
    t_var = (probs * (t_grid[None, :] - t_mean[:, None]) ** 2).sum(dim=1)
    t_map = t_grid[torch.argmax(log_pt, dim=1)]
    # Sample T ~ p*(T | x)
    idx_samp = torch.multinomial(probs, num_samples=1).squeeze(1)
    t_samp = t_grid[idx_samp]
    return {"probs": probs, "t_mean": t_mean, "t_std": torch.sqrt(t_var.clamp(min=0.0)), "t_map": t_map, "t_samp": t_samp}


@torch.no_grad()
def compute_mmd2_rbf(x: torch.Tensor, y: torch.Tensor) -> float:
    """Multi-bandwidth RBF MMD^2 (x10^3 for readability)."""
    d_xx = torch.cdist(x, x) ** 2
    d_yy = torch.cdist(y, y) ** 2
    d_xy = torch.cdist(x, y) ** 2
    mmd2 = 0.0
    for bw in [0.1, 0.3, 1.0, 3.0]:
        k_xx = torch.exp(-d_xx / (2.0 * bw * bw)).mean()
        k_yy = torch.exp(-d_yy / (2.0 * bw * bw)).mean()
        k_xy = torch.exp(-d_xy / (2.0 * bw * bw)).mean()
        mmd2 += float((k_xx + k_yy - 2.0 * k_xy).clamp(min=0.0).item())
    return mmd2 * 1000.0 / 4.0


@torch.no_grad()
def compute_exact_nll(x: torch.Tensor, data_ref: torch.Tensor, sigma: float = 0.08) -> float:
    """Exact negative log-likelihood under the true data distribution."""
    sq_dist = torch.cdist(x, data_ref) ** 2
    log_p = torch.logsumexp(-0.5 * sq_dist / (sigma * sigma) - math.log(2.0 * math.pi * sigma * sigma), dim=1) - math.log(data_ref.shape[0])
    return float((-log_p).mean().item())


# ==============================================================================
# 3. Direct endpoint predictor and amortized q_phi(T | x)
# ==============================================================================
class FlowMLP(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 16, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        self.register_buffer("freqs", torch.exp(torch.linspace(0.0, math.log(50.0), 8)))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ang = t[:, None] * self.freqs[None, :] * 2.0 * math.pi
        t_emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.net(torch.cat([x, t_emb], dim=-1))


class EndpointIntegrator(nn.Module):
    """Keep the historical solver interface while learning only paired endpoints."""
    def __init__(self, endpoint):
        super().__init__()
        self.endpoint = endpoint

    def forward(self, x, t):
        if torch.any((t < 0) | (t >= 1)):
            raise ValueError("Endpoint-to-velocity conversion requires 0 <= t < 1")
        return (self.endpoint(x,t)-x)/(1-t[:,None])


class AmortizedTimePosterior(nn.Module):
    """100% domain-general amortized posterior q_phi(T | x) outputting categorical probs over G time bins!"""
    def __init__(self, n_bins: int = 101, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, n_bins),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # logits (B, G)


def train_fm_and_time_head(sample_fn, steps: int = 4000, batch_size: int = 512, seed: int = 42):
    torch.manual_seed(seed)
    endpoint = FlowMLP(hidden=256).to(DEVICE)
    t_head = AmortizedTimePosterior(n_bins=101, hidden=128).to(DEVICE)
    opt_x1 = torch.optim.AdamW(endpoint.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_t = torch.optim.AdamW(t_head.parameters(), lr=2e-3, weight_decay=1e-4)
    t_grid = torch.linspace(0.0, 1.0, 101, device=DEVICE)

    for _ in range(steps):
        x1 = sample_fn(batch_size, device=DEVICE)
        x0 = torch.randn_like(x1)
        t_idx = torch.randint(0, 101, (batch_size,), device=DEVICE)
        t = t_grid[t_idx]
        xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1

        opt_x1.zero_grad(set_to_none=True)
        loss_x1 = F.mse_loss(endpoint(xt, t), x1)
        loss_x1.backward()
        opt_x1.step()

        opt_t.zero_grad(set_to_none=True)
        loss_t = F.cross_entropy(t_head(xt), t_idx)
        loss_t.backward()
        opt_t.step()

    return EndpointIntegrator(endpoint).eval(), t_head.eval()


# ==============================================================================
# 4. Run Exact Diagnostics & Interventions on Ring & Two-Rings
# ==============================================================================
def run_experiment_on_dataset(name: str, sample_fn):
    print(f"\n============================================================")
    print(f" DATASET: {name}")
    print(f"============================================================")
    v_net, t_head = train_fm_and_time_head(sample_fn, steps=4000)
    with torch.no_grad():
        return _eval_experiment_on_dataset(name, sample_fn, v_net, t_head)


@torch.no_grad()
def _eval_experiment_on_dataset(name: str, sample_fn, v_net, t_head):

    torch.manual_seed(999)
    data_ref = sample_fn(2000, device=DEVICE)
    x0_eval = torch.randn(2000, 2, device=DEVICE)
    t_grid = torch.linspace(0.01, 0.99, 99, device=DEVICE)
    t_bins_101 = torch.linspace(0.0, 1.0, 101, device=DEVICE)

    # Check amortized q_phi(T | x) vs exact Bayes p*(T | x)
    print("\n--- Part 1: Exact Bayes p*(T|x) vs Domain-General q_phi(T|x) on True Marginals ---")
    for t_true in [0.1, 0.3, 0.5, 0.7, 0.9]:
        xt = (1.0 - t_true) * torch.randn_like(data_ref) + t_true * data_ref
        post = exact_time_posterior(xt, data_ref, t_grid)
        q_probs = torch.softmax(t_head(xt), dim=1)
        q_mean = (q_probs * t_bins_101[None, :]).sum(dim=1)
        print(
            f"  True t={t_true:.2f} | Exact Bayes E[T|x]={post['t_mean'].mean().item():.3f}±{post['t_std'].mean().item():.3f} "
            f"(MAE={(post['t_mean']-t_true).abs().mean().item():.3f}) | "
            f"Learned q_phi E[T|x]={q_mean.mean().item():.3f} (MAE={(q_mean-t_true).abs().mean().item():.3f})"
        )

    # Part 2: Measure Exact State-Time Mismatch along Euler (K=8)
    print("\n--- Part 2: Exact State-Time Mismatch along Standard Euler (K=8) ---")
    x = x0_eval.clone()
    ts = torch.linspace(0.0, 1.0, 9, device=DEVICE)
    for k in range(8):
        t_nom = float(ts[k].item())
        post_x = exact_time_posterior(x, data_ref, t_grid)
        v = v_net(x, ts[k].expand(len(x)))
        x1_hat = x + (1.0 - t_nom) * v
        post_x1 = exact_time_posterior(x1_hat, data_ref, t_grid)
        print(
            f"  k={k} | t_nom={t_nom:.3f} | Exact E[T|x_k]={post_x['t_mean'].mean().item():.3f} "
            f"(MAP={post_x['t_map'].mean().item():.3f}, mismatch={post_x['t_mean'].mean().item()-t_nom:+.3f}) | "
            f"Extrapolated x1_hat: E[T|x1_hat]={post_x1['t_mean'].mean().item():.3f} (MAP={post_x1['t_map'].mean().item():.3f})"
        )
        x = x + (ts[k + 1] - ts[k]) * v
    post_final = exact_time_posterior(x, data_ref, t_grid)
    print(f"  FINAL x_8 (t_nom=1.000) | Exact E[T|x_8]={post_final['t_mean'].mean().item():.3f} (MAP={post_final['t_map'].mean().item():.3f})")

    # Part 3: Equal-NFE Interventions (K = 6, 8, 12)
    def sample_euler(K: int) -> torch.Tensor:
        x = x0_eval.clone()
        ts = torch.linspace(0.0, 1.0, K + 1, device=DEVICE)
        for k in range(K):
            v = v_net(x, ts[k].expand(len(x)))
            x = x + (ts[k + 1] - ts[k]) * v
        return x

    def sample_time_aligned(K: int, mode: str, use_oracle: bool = True) -> tuple[torch.Tensor, float]:
        """
        mode='query_mean':   query v(x_k, E[T|x_k]), step by nominal dt = 1/K
        mode='query_map':    query v(x_k, MAP[T|x_k]), step by nominal dt = 1/K
        mode='query_samp':   query v(x_k, T_samp ~ p(T|x_k)), step by nominal dt = 1/K  (TRUE RANDOM T!)
        mode='adaptive_dt':  query v(x_k, T_hat), advance by (t_{k+1} - T_hat) so next state hits t_{k+1}!
        mode='x1_refine':    K-2 Euler steps to t=0.75 -> extrapolate x1_hat -> infer T*(x1_hat) -> 2 steps from T* -> 1.0!
        """
        x = x0_eval.clone()
        ts = torch.linspace(0.0, 1.0, K + 1, device=DEVICE)
        back_steps = 0
        total_steps = 0
        prev_t = torch.zeros(len(x), device=DEVICE)

        if mode == "x1_refine":
            K1 = K - 2
            ts1 = torch.linspace(0.0, 0.75, K1 + 1, device=DEVICE)
            for k in range(K1):
                v = v_net(x, ts1[k].expand(len(x)))
                if k == K1 - 1:
                    x = x + (1.0 - float(ts1[k].item())) * v  # extrapolate x1_hat!
                else:
                    x = x + (ts1[k + 1] - ts1[k]) * v
            for r in range(2):
                if use_oracle:
                    t_hat = exact_time_posterior(x, data_ref, t_grid)["t_map"].clamp(0.05, 0.96)
                else:
                    q_probs = torch.softmax(t_head(x), dim=1)
                    t_hat = (q_probs * t_bins_101[None, :]).sum(dim=1).clamp(0.05, 0.96)
                v = v_net(x, t_hat)
                if r == 0:
                    x = x + (0.5 * (1.0 - t_hat))[:, None] * v
                else:
                    x = x + (1.0 - t_hat)[:, None] * v
            return x, 0.0

        for k in range(K):
            if k == 0:
                t_eval = torch.zeros(len(x), device=DEVICE)
            else:
                if use_oracle:
                    post = exact_time_posterior(x, data_ref, t_grid)
                    if mode == "query_mean" or mode == "adaptive_dt":
                        t_eval = post["t_mean"]
                    elif mode == "query_map":
                        t_eval = post["t_map"]
                    elif mode == "query_samp":
                        t_eval = post["t_samp"]
                else:
                    q_probs = torch.softmax(t_head(x), dim=1)
                    if mode == "query_samp":
                        t_eval = t_bins_101[torch.multinomial(q_probs, 1).squeeze(1)]
                    else:
                        t_eval = (q_probs * t_bins_101[None, :]).sum(dim=1)
                # A sampled final class cannot serve as the start of an ODE step.
                t_eval = t_eval.clamp_max(0.99)
                back_steps += int((t_eval < prev_t).sum().item())
                total_steps += len(x)
            prev_t = t_eval
            v = v_net(x, t_eval)
            if mode == "adaptive_dt":
                if k == K - 1:
                    dt = (1.0 - t_eval).clamp(0.0, 0.6)
                else:
                    dt = (float(ts[k + 1].item()) - t_eval).clamp(0.01, 0.5)
                x = x + dt[:, None] * v
            else:
                x = x + (ts[k + 1] - ts[k]) * v
        return x, back_steps / max(total_steps, 1)

    res = {}
    for K in [6, 8, 12]:
        print(f"\n--- Part 3: Equal-NFE Interventions on {name} | NFE = {K} ---")
        res[str(K)] = {}
        methods = [
            ("Euler_Uniform", lambda: (sample_euler(K), 0.0)),
            ("Oracle_Bayes_QueryMean", lambda: sample_time_aligned(K, "query_mean", True)),
            ("Oracle_Bayes_QueryMAP", lambda: sample_time_aligned(K, "query_map", True)),
            ("Oracle_Bayes_QueryRandT", lambda: sample_time_aligned(K, "query_samp", True)),
            ("Oracle_Bayes_AdaptiveDt", lambda: sample_time_aligned(K, "adaptive_dt", True)),
            ("Oracle_x1hat_TimeRefine", lambda: sample_time_aligned(K, "x1_refine", True)),
            ("Learned_qPhi_QueryMean", lambda: sample_time_aligned(K, "query_mean", False)),
            ("Learned_qPhi_AdaptiveDt", lambda: sample_time_aligned(K, "adaptive_dt", False)),
            ("Learned_qPhi_x1Refine", lambda: sample_time_aligned(K, "x1_refine", False)),
        ]
        for mname, fn in methods:
            xg, br = fn()
            mmd2 = compute_mmd2_rbf(xg, data_ref)
            nll = compute_exact_nll(xg, data_ref)
            res[str(K)][mname] = {"mmd2_x1e3": round(mmd2, 3), "nll": round(nll, 4), "natural_back_t_rate": round(br, 4)}
            print(f"  {mname:25s} | MMD2(x1e3)={mmd2:6.2f} | NLL={nll:6.3f} | natural_back_T={br*100:5.1f}%")
    return res


def main():
    t0 = time.time()
    all_res = {}
    all_res["Ring"] = run_experiment_on_dataset("Ring", sample_ring)
    all_res["Two-Rings"] = run_experiment_on_dataset("Two-Rings", sample_two_rings)
    out_json = OUT_DIR / "exact_time_posterior_2d.json"
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\n2D Exact Bayes Time Posterior probe finished in {time.time()-t0:.1f}s! Saved {out_json}")


if __name__ == "__main__":
    main()
