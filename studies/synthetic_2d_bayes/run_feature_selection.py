"""
Feature Selection Ablation on UniversalTimePolicy's 6 dimension-free input scalars:
  f0: t_k         (current time)
  f1: s_k         (relative prediction change ||x1_new - x1_old|| / ||x1_new||)
  f2: u_k         (normalized progress k / (K - 1))
  f3: log(K/12)   (step-budget conditioning)
  f4: dt_prev     (previous jump t_k - t_{k-1})
  f5: score_work  (normalized score path-work 0.5*(s_old+s_new).(dx)/D)

Tests 8 subsets (trained identically ONLY on Two-Rings K in {8, 12, 16}),
evaluated on 5 fresh seeds across:
  - Two-Rings (K = 6, 12, 20)
  - Zero-Shot Ring (K = 12, 20)
  - Zero-Shot 8-Gaussians (K = 12, 20)

Run from workspace root:
  .workspace\\python\\numeric-sequential\\Scripts\\python.exe -u .tmp\\flow-matching-ring\\run_feature_selection.py
"""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(".tmp/flow-matching-ring")


def sample_ring(n: int, device=DEVICE, radius: float = 3.0, std: float = 0.15) -> torch.Tensor:
    theta = torch.rand(n, device=device) * (2.0 * math.pi)
    r = torch.randn(n, device=device) * std + radius
    return torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)


def sample_two_rings(n: int, device=DEVICE, r1: float = 1.6, r2: float = 3.4, std: float = 0.15) -> torch.Tensor:
    half = n // 2
    p1 = sample_ring(half, device=device, radius=r1, std=std)
    p2 = sample_ring(n - half, device=device, radius=r2, std=std)
    pts = torch.cat([p1, p2], dim=0)
    return pts[torch.randperm(n, device=device)]


def sample_8gaussians(n: int, device=DEVICE, radius: float = 3.0, std: float = 0.22) -> torch.Tensor:
    angles = torch.arange(8, device=device, dtype=torch.float32) * (2.0 * math.pi / 8.0)
    centers = torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=-1)
    idx = torch.randint(0, 8, (n,), device=device)
    return centers[idx] + torch.randn(n, 2, device=device) * std


@torch.no_grad()
def multiscale_mmd2(x: torch.Tensor, y: torch.Tensor, sigmas=(0.1, 0.3, 1.0, 3.0)) -> float:
    n = min(x.shape[0], y.shape[0], 1500)
    x, y = x[:n], y[:n]
    dxx2 = torch.cdist(x, x, p=2.0).pow(2)
    dyy2 = torch.cdist(y, y, p=2.0).pow(2)
    dxy2 = torch.cdist(x, y, p=2.0).pow(2)
    eye = torch.eye(n, device=x.device, dtype=torch.bool)
    denom = n * (n - 1)
    mmd2 = 0.0
    for s in sigmas:
        g = 1.0 / (2.0 * s * s)
        kxx = torch.exp(-g * dxx2).masked_fill(eye, 0.0).sum() / denom
        kyy = torch.exp(-g * dyy2).masked_fill(eye, 0.0).sum() / denom
        kxy = torch.exp(-g * dxy2).mean()
        mmd2 += float((kxx + kyy - 2.0 * kxy).item())
    return (mmd2 / len(sigmas)) * 1e3


def multiscale_mmd2_diff(x: torch.Tensor, y: torch.Tensor, sigmas=(0.1, 0.3, 1.0, 3.0)) -> torch.Tensor:
    dxx2 = torch.cdist(x, x, p=2.0).pow(2)
    dyy2 = torch.cdist(y, y, p=2.0).pow(2)
    dxy2 = torch.cdist(x, y, p=2.0).pow(2)
    loss = 0.0
    for s in sigmas:
        g = 1.0 / (2.0 * s * s)
        loss = loss + (torch.exp(-g * dxx2).mean() + torch.exp(-g * dyy2).mean() - 2.0 * torch.exp(-g * dxy2).mean())
    return loss / len(sigmas)


class X1MLP(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t[:, None]
        return self.net(torch.cat([x, t], dim=-1))


def train_backbone(data_fn, steps: int = 4000, batch_size: int = 256, lr: float = 2e-3, seed: int = 42) -> X1MLP:
    torch.manual_seed(seed)
    model = X1MLP(hidden=128).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    model.train()
    for _ in range(steps):
        x0 = torch.randn(batch_size, 2, device=DEVICE)
        x1 = data_fn(batch_size, device=DEVICE)
        t = torch.rand(batch_size, 1, device=DEVICE) * 0.995
        xt = (1.0 - t) * x0 + t * x1
        loss = torch.mean((model(xt, t) - x1) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def model_score_no_grad(x: torch.Tensor, x1_hat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    omt = (1.0 - t).clamp(min=0.08)
    return (t * x1_hat - x) / (omt ** 2)


class MaskedTimePolicy(nn.Module):
    def __init__(self, feat_indices: list, hidden: int = 32):
        super().__init__()
        self.feat_indices = feat_indices
        in_dim = len(feat_indices)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def sample_t(self, feats_6d: torch.Tensor, u_k: float) -> torch.Tensor:
        z = feats_6d[:, self.feat_indices]
        out = self.net(z)
        u_c = max(min(u_k, 0.95), 0.05)
        base_logit = math.log(u_c / (1.0 - u_c))
        mu = base_logit + 2.8 * torch.tanh(out[:, 0:1])
        sigma = 0.06 + 0.70 * torch.sigmoid(out[:, 1:2] - 1.0)
        return torch.sigmoid(mu + sigma * torch.randn_like(mu)).clamp(0.02, 0.97)


def rollout(model: nn.Module, policy: MaskedTimePolicy, x0: torch.Tensor, K: int):
    B, D = x0.shape
    t_cur = torch.zeros(B, 1, device=x0.device)
    x_cur = x0
    x1_cur = model(x_cur, t_cur)
    s_k = torch.zeros(B, 1, device=x0.device)
    dt_prev = torch.zeros(B, 1, device=x0.device)
    sw_k = torch.zeros(B, 1, device=x0.device)
    with torch.no_grad():
        sc_cur = model_score_no_grad(x_cur, x1_cur, t_cur)

    k_val = math.log(float(K) / 12.0)
    k_vec = torch.full((B, 1), k_val, device=x0.device)

    for k in range(1, K):
        u_k = k / float(K - 1)
        u_vec = torch.full((B, 1), u_k, device=x0.device)
        feats_6d = torch.cat([t_cur, s_k, u_vec, k_vec, dt_prev, sw_k], dim=-1)
        t_next = policy.sample_t(feats_6d, u_k)

        is_bwd = t_next < t_cur
        denom = (1.0 - t_cur).clamp(min=1e-3)
        x_euler = ((1.0 - t_next) / denom) * x_cur + ((t_next - t_cur) / denom) * x1_cur
        x_reint = (1.0 - t_next) * x0 + t_next * x1_cur
        x_next = torch.where(is_bwd, x_reint, x_euler)

        x1_new = model(x_next, t_next)
        with torch.no_grad():
            dx1 = torch.linalg.norm(x1_new - x1_cur, dim=-1, keepdim=True)
            norm_x1 = torch.linalg.norm(x1_new, dim=-1, keepdim=True).clamp(min=0.5)
            s_k = (dx1 / norm_x1).clamp(0.0, 2.0)
            dt_prev = (t_next - t_cur).detach()
            sc_new = model_score_no_grad(x_next, x1_new, t_next)
            sw_k = (0.5 * torch.sum((sc_cur + sc_new) * (x_next - x_cur), dim=-1, keepdim=True) / float(D)).clamp(-3.0, 3.0)
            sc_cur = sc_new

        t_cur, x_cur, x1_cur = t_next, x_next, x1_new
    return x1_cur


def train_policy(model_two: nn.Module, feat_indices: list, n_iters: int = 180, seed: int = 2026) -> MaskedTimePolicy:
    torch.manual_seed(seed)
    for p in model_two.parameters():
        p.requires_grad_(False)
    policy = MaskedTimePolicy(feat_indices, hidden=32).to(DEVICE)
    opt = torch.optim.AdamW(policy.parameters(), lr=1.5e-2, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters)
    k_choices = [8, 12, 16]
    for it in range(n_iters):
        K_tr = k_choices[it % 3]
        x0 = torch.randn(512, 2, device=DEVICE)
        ref = sample_two_rings(512, device=DEVICE)
        pts = rollout(model_two, policy, x0, K_tr)
        loss = multiscale_mmd2_diff(pts, ref)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
        opt.step()
        sched.step()
    policy.eval()
    for p in model_two.parameters():
        p.requires_grad_(True)
    return policy


def main():
    t0 = time.time()
    print(f"Device: {DEVICE}")
    model_two = train_backbone(sample_two_rings, steps=4000, seed=42)
    model_ring = train_backbone(sample_ring, steps=4000, seed=42)
    model_8g = train_backbone(sample_8gaussians, steps=4000, seed=42)

    # Feature indices: 0=t_k, 1=s_k, 2=u_k, 3=logK, 4=dt_prev, 5=score_work
    subsets = [
        ("Full_6D [t,s,u,logK,dt,sw]", [0, 1, 2, 3, 4, 5]),
        ("Drop_score_work (5D)",       [0, 1, 2, 3, 4]),
        ("Drop_dt_prev (5D)",          [0, 1, 2, 3, 5]),
        ("Drop_s_k (5D)",              [0, 2, 3, 4, 5]),
        ("Drop_logK (5D)",             [0, 1, 2, 4, 5]),
        ("Drop_t_k (5D)",              [1, 2, 3, 4, 5]),
        ("Core_4D [t,s,u,logK]",       [0, 1, 2, 3]),
        ("TimeOnly_3D [t,u,logK]",     [0, 2, 3]),
    ]

    seeds = [1001, 2002, 3003, 4004, 5005]
    eval_suite = [
        ("2R_K6",  model_two,  sample_two_rings,  6),
        ("2R_K12", model_two,  sample_two_rings,  12),
        ("2R_K20", model_two,  sample_two_rings,  20),
        ("R_K12",  model_ring, sample_ring,       12),
        ("R_K20",  model_ring, sample_ring,       20),
        ("8G_K12", model_8g,   sample_8gaussians, 12),
        ("8G_K20", model_8g,   sample_8gaussians, 20),
    ]

    results = {}
    print("\nFeature Selection Ablation (MMD^2 * 1e3, 5 seeds each, lower is better):")
    header = f"{'Subset':28s} | {'2R_K6':>6s} {'2R_K12':>6s} {'2R_K20':>6s} | {'R_K12':>5s} {'R_K20':>5s} | {'8G_K12':>6s} {'8G_K20':>6s} | {'Avg2R':>5s} {'AvgZS':>5s}"
    print(header)
    print("-" * len(header))

    for name, idx_list in subsets:
        pol = train_policy(model_two, idx_list, n_iters=180, seed=2026)
        row = {}
        with torch.no_grad():
            for tag, mdl, fn, K in eval_suite:
                vals = []
                for sd in seeds:
                    torch.manual_seed(sd)
                    x0 = torch.randn(2500, 2, device=DEVICE)
                    ref = fn(2500, device=DEVICE)
                    pts = rollout(mdl, pol, x0, K)
                    vals.append(multiscale_mmd2(pts, ref))
                row[tag] = round(sum(vals) / len(vals), 2)
        avg_2r = round((row["2R_K6"] + row["2R_K12"] + row["2R_K20"]) / 3.0, 2)
        avg_zs = round((row["R_K12"] + row["R_K20"] + row["8G_K12"] + row["8G_K20"]) / 4.0, 2)
        row["Avg2R"] = avg_2r
        row["AvgZS"] = avg_zs
        results[name] = row
        print(
            f"{name:28s} | {row['2R_K6']:6.2f} {row['2R_K12']:6.2f} {row['2R_K20']:6.2f} | "
            f"{row['R_K12']:5.2f} {row['R_K20']:5.2f} | {row['8G_K12']:6.2f} {row['8G_K20']:6.2f} | "
            f"{avg_2r:5.2f} {avg_zs:5.2f}"
        )

    with open(OUT_DIR / "feature_selection_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {OUT_DIR / 'feature_selection_results.json'}")


if __name__ == "__main__":
    main()
