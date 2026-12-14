"""Replay a frozen JiT checkpoint on a short ImageNet Euler grid."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import numpy as np
from PIL import Image, ImageDraw
from safetensors.torch import load_file


CHECKPOINT_SHA = "b68278f2e16a2842bbc17e7d38bc08d22475e1d748bb2e672a9b7e8aff5b4772"
REVISION = "55bc0293ad8e4de5b94f9728e8d3663814c10bb7"
GRID = tuple(i / 32 for i in range(32))
SHOWN = (1, 8, 16, 24, 32)
LABELS = ((207, "Golden retriever"), (281, "Tabby cat"), (340, "Zebra"), (130, "Flamingo"),
          (933, "Cheeseburger"), (970, "Alpine landscape"))
SEED = 169300


def load_model(directory):
    sys.path.insert(0, str(directory / "deps"))
    code = directory / "jit_transformer_2d.py"
    spec = importlib.util.spec_from_file_location("jit_transformer_2d", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((directory / "config.json").read_text(encoding="utf8"))
    model = module.JiTTransformer2DModel(**{key: value for key, value in config.items() if not key.startswith("_")})
    weights = directory / "jit-b-16.safetensors"
    with weights.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA:
        raise ValueError(f"Unexpected checkpoint checksum: {digest}")
    model.load_state_dict(load_file(weights), strict=True)
    return model.eval().requires_grad_(False).cuda(), hashlib.sha256(code.read_bytes()).hexdigest()


def as_image(samples):
    return samples.clip(-1, 1).add(1).mul(127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def contact_sheet(out, name, stages, final):
    width, padding, top = 144, 8, 29
    columns = [*stages.values(), final]
    sheet = Image.new("RGB", (150 + len(columns) * (width + padding), top + len(final) * (width + padding)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, title in enumerate([*(f"Endpoint call {i}" for i in stages), "Final Euler"]):
        draw.text((150 + col * (width + padding), 6), title, fill="#23384a")
    for row, (_, label) in enumerate(LABELS):
        y = top + row * (width + padding)
        draw.text((9, y + 64), label, fill="#23384a")
        for col, images in enumerate(columns):
            tile = Image.fromarray(images[row]).resize((width, width), Image.Resampling.LANCZOS)
            sheet.paste(tile, (150 + col * (width + padding), y))
    sheet.save(out / name)


@torch.inference_mode()
def predict_endpoint(model, state, labels, t, cfg):
    guide = cfg != 1 and .1 < t < 1
    images = torch.cat((state, state)) if guide else state
    classes = torch.cat((labels, torch.full_like(labels, 1000))) if guide else labels
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output, = model(images, state.new_full((len(images),), t), classes, return_dict=False)
    output = output.float()
    conditional = output[:len(labels)]
    endpoint = output[len(labels):] + cfg * (conditional - output[len(labels):]) if guide else conditional
    return endpoint, 2 if guide else 1


@torch.inference_mode()
def sample(model, start, labels, cfg):
    state = start.clone()
    stages, endpoints, calls = {}, [], 0
    for i, t in enumerate(GRID, 1):
        endpoint, cost = predict_endpoint(model, state, labels, t, cfg)
        calls += cost
        if i in SHOWN:
            stages[i] = as_image(endpoint)
        if not torch.isfinite(endpoint).all():
            raise RuntimeError(f"Nonfinite output at call {i}")
        endpoints.append(endpoint.cpu())
        state = state + (endpoint - state) / (len(GRID) * max(1 - t, .05))
    return stages, as_image(state), torch.stack(endpoints).numpy(), calls


def run(args):
    started = perf_counter()
    torch.set_num_threads(2)
    model, code_sha = load_model(args.checkpoint_dir)
    labels = torch.tensor([label for label, _ in LABELS], device="cuda")
    start = torch.randn((len(labels), 3, 256, 256), generator=torch.Generator().manual_seed(SEED)).cuda()
    args.out.mkdir(parents=True, exist_ok=False)
    calls = {}
    for cfg in (1, 3):
        stages, final, outputs, nfe = sample(model, start, labels, cfg)
        calls[cfg] = nfe
        contact_sheet(args.out, f"jit_cfg{cfg}_outputs.png", stages, final)
        np.save(args.out / f"final_cfg{cfg}.npy", final)
        np.save(args.out / f"endpoint_cfg{cfg}.npy", outputs)
        print(f"CFG {cfg}: {nfe} model evaluations per image", flush=True)
    assert calls == {1: 32, 3: 60}
    np.save(args.out / "initial.npy", start.cpu().numpy())
    info = dict(model="JiT-B/16", revision=REVISION, weight_sha256=CHECKPOINT_SHA, model_code_sha256=code_sha,
                cfg_nfe=calls, queries=GRID, seed=SEED, classes=LABELS, torch=torch.__version__,
                device=torch.cuda.get_device_name(), arithmetic="bf16 autocast, fp32 integration",
                time_denominator_floor=.05, guidance_active="0.1 < t < 1", seconds=perf_counter() - started)
    (args.out / "meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    run(parser.parse_args())
