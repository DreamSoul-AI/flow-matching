"""FP32 local integration convergence on the first eight paired Euler trajectories."""
import argparse
import json
from pathlib import Path

import torch

from compare_progress import K, MODELS, PROBES, SiT, dot, geometry


def field(net, x, t, y):
    labels = torch.cat([y, torch.full_like(y, 1000)])
    a, b = net(torch.cat([x, x]), x.new_full((len(labels),), t), labels).chunk(2)
    return torch.cat([b[:, :3] + 1.5 * (a[:, :3] - b[:, :3]), a[:, 3:]], dim=1)


def midpoint(net, x, t, h, y, parts, v):
    dt = h / parts
    for j in range(parts):
        s = t + j * dt
        if j:
            v = field(net, x, s, y)
        x = x + dt * field(net, x + dt / 2 * v, s + dt / 2, y)
    return x


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.device("meta"):
        net = SiT()
    sd = torch.load(MODELS / "SiT-XL-2-256/SiT-XL-2-256.pt", map_location="cpu",
                    weights_only=True, mmap=True)
    net.load_state_dict(sd.get("ema", sd), strict=True, assign=True)
    net.to(device="cuda", dtype=torch.float32).eval()
    del sd
    rng = torch.Generator().manual_seed(20261213)
    y = torch.randperm(1000, generator=rng)[:8].cuda()
    x0 = torch.randn(32, 4, 32, 32, generator=rng)[:8].cuda()
    x = x0
    h = 1 / K
    with args.output.open("x", encoding="utf8") as f:
        for i in range(K):
            t = i / K
            v = field(net, x, t, y)
            euler = x + h * v
            if i in PROBES:
                delta, change = geometry(x0, x, v, t, h)
                a = midpoint(net, x, t, h, y, 2, v)
                b = midpoint(net, x, t, h, y, 4, v)
                residual = b - euler
                optimal = dot(residual, v) / dot(v, v).clamp_min(1e-12)
                error = residual - change[:, None, None, None] * v
                report = dict(step=i, delta=delta.tolist(), correction=change.tolist(),
                              optimal=optimal.tolist(), gap_sq=dot(b-a, b-a).tolist(),
                              euler_sq=dot(residual, residual).tolist(),
                              corrected_sq=dot(error, error).tolist())
                print(json.dumps(report, allow_nan=False), file=f, flush=True)
                print(i, flush=True)
            x = euler


if __name__ == "__main__":
    main()
