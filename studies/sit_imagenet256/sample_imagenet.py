"""Produce paired, memory-mapped RGB batches for ADM evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_sit_bayes import sit_v_cfg
from benchmark_sota_baselines import make_time_shift_grid, sample_ab2_grid, sample_euler_grid
from run_sit_time_posterior import LatentTimePosteriorHead
from sit_models import load_sd_vae_decoder, load_sit_xl_2

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / ".shared/models/modelscope"


def per_step(net, head, x, y, k):
    for i in range(k):
        t = x.new_full((len(x),), i / k)
        end = x + (1 - i / k) * sit_v_cfg(net, x, t, y, 2.0)
        if i == k - 1:
            return end
        pred = (head(end).argmax(1).float() / 100).clamp(0.05, 0.99)
        weight = (1 / k) / (pred - t).clamp_min(1 / k)
        x = x + weight[:, None, None, None] * (end - x)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--k", type=int, choices=[8, 12, 20], default=8)
    p.add_argument("--seed", type=int, default=20261213)
    args = p.parse_args()
    if args.n < 2 or args.n > 50000:
        p.error("expected 2 to 50000 samples")
    args.output.mkdir(parents=True, exist_ok=False)
    net = load_sit_xl_2(MODELS / "SiT-XL-2-256/SiT-XL-2-256.pt", device="cuda", dtype=torch.bfloat16)
    vae = load_sd_vae_decoder(MODELS / "sd-vae-ft-ema/diffusion_pytorch_model.safetensors",
                              device="cuda", dtype=torch.float16)
    head = LatentTimePosteriorHead(n_bins=101)
    head.load_state_dict(torch.load(ROOT / ".tmp/sit_time_posterior_head/q_phi_sit_latent.pt",
                                    map_location="cpu", weights_only=True))
    head.cuda().eval()
    rng = torch.Generator().manual_seed(args.seed)
    labels = torch.randperm(1000, generator=rng).repeat(50)[:args.n]
    k = args.k
    samplers = {
        "euler": lambda: sample_euler_grid(net, x, y, make_time_shift_grid(k), 2.0),
        "ab2_s3": lambda: sample_ab2_grid(net, x, y, make_time_shift_grid(k, 3), 2.0),
        "per_step": lambda: per_step(net, head, x, y, k),
    }
    arrays = {name: np.lib.format.open_memmap(args.output / (name + ".npy"), mode="w+",
              dtype=np.uint8, shape=(args.n, 256, 256, 3)) for name in samplers}
    for start in range(0, args.n, 16):
        y = labels[start:start + 16].cuda()
        x = torch.randn(len(y), 4, 32, 32, generator=rng).cuda()
        for name, fn in samplers.items():
            imgs = vae.decode(fn())
            if not torch.isfinite(imgs).all():
                raise ValueError(f"Non-finite output at {start} for {name}")
            arrays[name][start:start + len(y)] = (127.5 * imgs + 128).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    for arr in arrays.values():
        arr.flush()
    meta = dict(n=args.n, seed=args.seed, labels=labels.tolist(), k=k, cfg=2.0,
                methods=list(samplers), torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    (args.output / "complete.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    main()
