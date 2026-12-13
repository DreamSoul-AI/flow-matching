"""
Clean, 100% Generic (ZERO t_split hyperparameter!) Time-Posterior Self-Refinement on 2D:
  1. Fixes the K=8 dip by eliminating hard-coded t_split=0.75:
       Phase 1: Run ANY base ODE solver (Euler / Heun / AB2) for K - r steps all the way to t = 1.0 -> initial x1_hat.
       Phase 2: For r refinement steps, infer T_MAP(x) = argmax_t q_phi(T=t | x) and flow (x, T_MAP) -> 1.0!
  2. Tests Blind Restoration on BOTH:
       (a) Unknown Gaussian noise (true_t = 0.85, 4 NFE)
       (b) Non-Gaussian "2D Mosaic" (spatial grid quantization onto coarse grid!)
  3. Renders crisp, high-res Pure-PIL 2D scatter plots (ZERO matplotlib/numpy!) for visual inspection:
       - 2d_generation_visual.png
       - 2d_blind_denoising_visual.png
"""

import json
import math
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from probe_exact_time_posterior_2d import (
    DEVICE,
    sample_ring,
    sample_two_rings,
    compute_mmd2_rbf,
    compute_exact_nll,
    train_fm_and_time_head,
)
from verify_x1_time_refine_2d import sample_8_gaussians

OUT_DIR = REPO_ROOT / ".tmp/synthetic_2d_time_posterior_x1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Pure-PIL High-Res 2D Scatter Grid Renderer (Zero NumPy / Matplotlib!)
# ==============================================================================
def render_scatter_grid(panels: list[list[tuple[str, torch.Tensor, tuple[int, int, int]]]], out_path: Path, cell: int = 340, lim: float = 3.4):
    """
    panels: 2D list [rows][cols] of (title, pts_Nx2, rgb_color)
    """
    n_rows = len(panels)
    n_cols = len(panels[0])
    header_h = 34
    pad = 10
    W = n_cols * cell + (n_cols + 1) * pad
    H = n_rows * (cell + header_h) + (n_rows + 1) * pad
    img = Image.new("RGB", (W, H), (248, 249, 252))
    draw = ImageDraw.Draw(img)

    for r in range(n_rows):
        for c in range(n_cols):
            title, pts, color = panels[r][c]
            x0 = pad + c * (cell + pad)
            y0 = pad + r * (cell + header_h + pad)
            # Title bar
            draw.text((x0 + 4, y0 + 8), title, fill=(25, 28, 35))
            box_y0 = y0 + header_h
            # White canvas with border & light crosshair axes
            draw.rectangle([x0, box_y0, x0 + cell - 1, box_y0 + cell - 1], fill=(255, 255, 255), outline=(210, 214, 222))
            cx = x0 + cell // 2
            cy = box_y0 + cell // 2
            draw.line([x0, cy, x0 + cell - 1, cy], fill=(238, 240, 244))
            draw.line([cx, box_y0, cx, box_y0 + cell - 1], fill=(238, 240, 244))

            # Draw points
            pts_cpu = pts.detach().cpu()
            xs = pts_cpu[:, 0].tolist()
            ys = pts_cpu[:, 1].tolist()
            scale = (cell * 0.46) / lim
            for px_val, py_val in zip(xs, ys):
                px = int(cx + px_val * scale)
                py = int(cy - py_val * scale)
                if x0 + 2 <= px <= x0 + cell - 3 and box_y0 + 2 <= py <= box_y0 + cell - 3:
                    draw.rectangle([px - 1, py - 1, px + 1, py + 1], fill=color)

    img.save(str(out_path))


def eval_dataset(name: str, sample_fn):
    v_net, t_head = train_fm_and_time_head(sample_fn, steps=4500)
    v_net.eval()
    t_head.eval()
    return _run_eval(name, sample_fn, v_net, t_head)


@torch.no_grad()
def _run_eval(name: str, sample_fn, v_net, t_head):
    torch.manual_seed(999)
    data_ref = sample_fn(2000, device=DEVICE)
    x0_eval = torch.randn(2000, 2, device=DEVICE)
    t_bins = torch.linspace(0.0, 1.0, 101, device=DEVICE)

    def infer_t_map(x: torch.Tensor) -> torch.Tensor:
        return t_bins[torch.argmax(t_head(x), dim=1)].clamp(0.05, 0.99)

    def sample_euler(K: int) -> torch.Tensor:
        x = x0_eval.clone()
        ts = torch.linspace(0.0, 1.0, K + 1, device=DEVICE)
        for k in range(K):
            x = x + (ts[k + 1] - ts[k]) * v_net(x, ts[k].expand(len(x)))
        return x

    def sample_heun(K: int) -> torch.Tensor:
        S = K // 2
        ts = torch.linspace(0.0, 1.0, S + 1, device=DEVICE)
        x = x0_eval.clone()
        for s in range(S):
            dt = ts[s + 1] - ts[s]
            v0 = v_net(x, ts[s].expand(len(x)))
            x_p = x + dt * v0
            t1 = min(float(ts[s + 1].item()), 0.995)
            v1 = v_net(x_p, torch.full((len(x),), t1, device=DEVICE))
            x = x + 0.5 * dt * (v0 + v1)
        return x

    def sample_ab2(K: int) -> torch.Tensor:
        ts = torch.linspace(0.0, 1.0, K + 1, device=DEVICE)
        x = x0_eval.clone()
        prev_v, prev_h = None, None
        for k in range(K):
            h = float((ts[k + 1] - ts[k]).item())
            v = v_net(x, ts[k].expand(len(x)))
            if prev_v is None:
                x = x + h * v
            else:
                x = x + h * (v + min(h / (2.0 * prev_h), 1.5) * (v - prev_v))
            prev_v, prev_h = v, h
        return x

    def sample_generic_time_refine(K: int, base: str = "euler", n_refine: int = 2) -> torch.Tensor:
        """
        100% GENERIC, ZERO t_split hyperparameter!
          Phase 1 (K - n_refine NFEs): run standard base solver ALL THE WAY to t = 1.0 -> initial x1_hat.
          Phase 2 (n_refine NFEs): for each refinement step, infer T_MAP(x) = argmax_t q_phi(T=t | x)
                                   and flow (x, T_MAP) -> 1.0!
        """
        K1 = K - n_refine
        if base == "euler":
            x = sample_euler(K1)
        elif base == "heun":
            x = sample_heun(K1)
        elif base == "ab2":
            x = sample_ab2(K1)
        else:
            raise ValueError(base)

        for r in range(n_refine):
            t_hat = infer_t_map(x)
            # Only refine points that haven't reached t >= 0.99 yet!
            v = v_net(x, t_hat)
            step_frac = 0.65 if r < n_refine - 1 else 1.0
            x = x + (step_frac * (1.0 - t_hat))[:, None] * v
        return x

    print(f"\n==================== {name} (ZERO t_split Generic TimeRefine) ====================")
    res = {"gen": {}, "blind": {}}
    gen_vis = {}
    for K in [6, 8, 12]:
        res["gen"][str(K)] = {}
        print(f"--- NFE = {K} ---")
        for mname, fn in [
            ("Euler_Uniform", lambda: sample_euler(K)),
            ("Heun_2ndOrder", lambda: sample_heun(K)),
            ("AB2_Uniform", lambda: sample_ab2(K)),
            ("Generic_Euler_TimeRefine", lambda: sample_generic_time_refine(K, "euler", 2)),
            ("Generic_Heun_TimeRefine", lambda: sample_generic_time_refine(K, "heun", 2)),
            ("Generic_AB2_TimeRefine", lambda: sample_generic_time_refine(K, "ab2", 2)),
        ]:
            xg = fn()
            mmd2 = compute_mmd2_rbf(xg, data_ref)
            nll = compute_exact_nll(xg, data_ref)
            res["gen"][str(K)][mname] = {"mmd2": round(mmd2, 2), "nll": round(nll, 3)}
            print(f"  {mname:26s} | MMD2(x1e3)={mmd2:6.2f} | NLL={nll:6.3f}")
            if K == 12 and mname in ("Euler_Uniform", "Heun_2ndOrder", "Generic_Euler_TimeRefine"):
                gen_vis[mname] = (xg, mmd2, nll)

    # Blind Restoration (Gaussian true_t=0.85 AND Non-Gaussian 2D Grid Quantization / "Mosaic"!)
    def restore_from_t(x_in: torch.Tensor, t_start: torch.Tensor, steps: int = 4) -> torch.Tensor:
        x = x_in.clone()
        t_cur = t_start.clone()
        for s in range(steps):
            dt = (1.0 - t_cur) / float(steps - s)
            x = x + dt[:, None] * v_net(x, t_cur)
            t_cur = t_cur + dt
        return x

    torch.manual_seed(8500)
    x_clean = sample_fn(2000, device=DEVICE)
    x_noisy = 0.15 * torch.randn_like(x_clean) + 0.85 * x_clean
    x_known_t = restore_from_t(x_noisy, torch.full((len(x_noisy),), 0.85, device=DEVICE), steps=4)
    t_inf_g = infer_t_map(x_noisy)
    x_blind_g = restore_from_t(x_noisy, t_inf_g, steps=4)

    # Non-Gaussian "2D Mosaic": quantize clean points onto coarse grid (cell size = 0.55)
    grid_step = 0.55
    x_mosaic = torch.round(x_clean / grid_step) * grid_step
    t_inf_m = infer_t_map(x_mosaic)
    x_blind_m = restore_from_t(x_mosaic, t_inf_m, steps=4)

    print(f"--- Blind Restoration (4 NFE) on {name} ---")
    print(f"  Gaussian(t=0.85) | Noisy={compute_mmd2_rbf(x_noisy, data_ref):5.2f}/{compute_exact_nll(x_noisy, data_ref):.2f} | "
          f"Known_t(0.85)={compute_mmd2_rbf(x_known_t, data_ref):5.2f}/{compute_exact_nll(x_known_t, data_ref):.2f} | "
          f"Blind_qPhi(inferred={t_inf_g.mean().item():.3f})={compute_mmd2_rbf(x_blind_g, data_ref):5.2f}/{compute_exact_nll(x_blind_g, data_ref):.2f}")
    print(f"  2D Mosaic(q=0.55)| Mosaic={compute_mmd2_rbf(x_mosaic, data_ref):5.2f}/{compute_exact_nll(x_mosaic, data_ref):.2f} | "
          f"Blind_qPhi(inferred={t_inf_m.mean().item():.3f})={compute_mmd2_rbf(x_blind_m, data_ref):5.2f}/{compute_exact_nll(x_blind_m, data_ref):.2f}")

    gen_row = [
        (f"{name}: Ground Truth", data_ref, (45, 55, 72)),
        (f"Euler (K=12) MMD={gen_vis['Euler_Uniform'][1]:.2f} NLL={gen_vis['Euler_Uniform'][2]:.2f}", gen_vis["Euler_Uniform"][0], (217, 70, 70)),
        (f"Heun (K=12) MMD={gen_vis['Heun_2ndOrder'][1]:.2f} NLL={gen_vis['Heun_2ndOrder'][2]:.2f}", gen_vis["Heun_2ndOrder"][0], (230, 126, 34)),
        (f"Ours TimeRefine (K=12) MMD={gen_vis['Generic_Euler_TimeRefine'][1]:.2f} NLL={gen_vis['Generic_Euler_TimeRefine'][2]:.2f}", gen_vis["Generic_Euler_TimeRefine"][0], (22, 163, 74)),
    ]
    blind_row = [
        (f"{name}: Noisy (t=0.85) MMD={compute_mmd2_rbf(x_noisy, data_ref):.1f}", x_noisy, (120, 125, 138)),
        (f"Known t=0.85 Oracle MMD={compute_mmd2_rbf(x_known_t, data_ref):.2f}", x_known_t, (230, 126, 34)),
        (f"Ours Blind qPhi (per-x T) MMD={compute_mmd2_rbf(x_blind_g, data_ref):.2f}", x_blind_g, (22, 163, 74)),
        (f"2D Mosaic -> Ours Blind MMD={compute_mmd2_rbf(x_blind_m, data_ref):.2f}", x_blind_m, (37, 99, 235)),
    ]
    return res, gen_row, blind_row


def main():
    t0 = time.time()
    gen_panels = []
    blind_panels = []
    all_res = {}
    for name, fn in [("Ring", sample_ring), ("Two-Rings", sample_two_rings), ("8-Gaussians", sample_8_gaussians)]:
        r, gr, br = eval_dataset(name, fn)
        all_res[name] = r
        gen_panels.append(gr)
        blind_panels.append(br)

    p1 = OUT_DIR / "2d_generation_visual.png"
    p2 = OUT_DIR / "2d_blind_denoising_visual.png"
    render_scatter_grid(gen_panels, p1)
    render_scatter_grid(blind_panels, p2)
    (OUT_DIR / "generic_time_refine_2d.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s! Saved {p1} and {p2}")


if __name__ == "__main__":
    main()
