"""Compare JiT cache payloads on a common refresh mask and fixed call budgets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from monotone_baseline_preflight import integrate
from next_query_budget import step, tail
from preview_endpoints import CHECKPOINT_SHA, GRID, LABELS, as_image, load_model, predict_endpoint


CFG = 3
ANCHOR = .5
PAST = 15 / 32
PREFIX_NFE = 30
TAIL_GRID = tuple(np.linspace(ANCHOR, 1., 33))
BUDGETS = (8, 12, 15)
SEEDS = (169300, 169351, 169352, 169353, 169354)
METHODS = ("hold_x1", "easy_residual", "tea_residual", "spectrum")


def refresh_indices(budget):
    grid = {1, 2, 3, 4, *np.rint(np.linspace(5, 31, budget-4)).astype(int).tolist()}
    assert len(grid) == budget and min(grid) == 1 and max(grid) == 31
    return tuple(sorted(grid))


class JiTBranchCache:
    """Hold both CFG branches until the ordinary final CFG combination."""

    def __init__(self, model, labels):
        self.model = model
        self.labels = torch.cat((labels, torch.full_like(labels, 1000)))
        self.batch = len(labels)
        self.projected = None
        self.hidden = None
        self.patch_hook = model.x_embedder.register_forward_hook(self.capture_patch)
        self.hidden_hook = model.blocks[-1].register_forward_hook(self.capture_hidden)

    def close(self):
        self.patch_hook.remove()
        self.hidden_hook.remove()

    def capture_patch(self, module, args, output):
        self.projected = output

    def capture_hidden(self, module, args, output):
        self.hidden = output[:, self.model.in_context_len:]

    def guide(self, output):
        output = output.float()
        cond, uncond = output.split(self.batch)
        return uncond + CFG * (cond-uncond)

    def position(self, patch, h, w):
        return patch + self.model._interpolate_pos_encoding(patch, h, w)

    def trunk(self, images, t):
        times = images.new_full((len(images),), t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            at_end, = self.model(images, times, self.labels, return_dict=False)
            h, w = self.model._get_patch_grid(images)
            at_start = self.position(self.projected, h, w)
        assert self.hidden.shape == at_start.shape and len(at_end) == 2*self.batch
        return at_end.float(), at_start, self.hidden

    def head(self, images, t, features=None, residual=None):
        model = self.model
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, w = model._get_patch_grid(images)
            x = features
            if residual is not None:
                x = self.position(model.x_embedder(images), h, w) + residual
            times = images.new_full((len(images),), t)
            cond = model.t_embedder(times, dtype=images.dtype) + model.y_embedder(self.labels).to(images.dtype)
            shift, scale = model.adaLN_modulation_final(model.act_final(cond)).chunk(2, dim=1)
            x = model.linear_final(model.norm_final(x) * (1 + scale[:, None]) + shift[:, None])
            x = x.reshape(len(images), h, w, model.patch_size, model.patch_size, model.out_channels)
            x = torch.einsum("nhwpqc->nchpwq", x)
            return x.reshape_as(images)


def forecaster(history, t):
    # Solve the dual ridge weights once per query, shared across feature channels.
    basis = np.polynomial.chebyshev.chebvander([4*(q-ANCHOR)-1 for q, _ in history], 3)
    current = np.polynomial.chebyshev.chebvander(4*(t-ANCHOR)-1, 3).ravel()
    weights = basis @ np.linalg.solve(basis.T @ basis + .1*np.eye(4), current)
    history_tensors = [values for _, values in history]
    values = torch.stack(history_tensors).float()
    coeff = values.new_tensor(weights).reshape(-1, 1, 1, 1)
    return (coeff*values).sum(0).to(history_tensors[-1].dtype)


def sample_cache(cache, state, endpoint, method, indices):
    indices = set(indices)
    history = []
    residual = None
    full, partial = [], []
    for i, (t, following) in enumerate(zip(TAIL_GRID[:-1], TAIL_GRID[1:])):
        if i:
            images = torch.cat((state, state))
            if i in indices:
                exact, start, hidden = cache.trunk(images, t)
                if method == "easy_residual":
                    residual = exact - images
                elif method == "tea_residual":
                    residual = hidden - start
                elif method == "spectrum":
                    history = [*history, (t, hidden)][-8:]
                estimated = exact
                full.append(t)
            else:
                if method == "easy_residual":
                    estimated = images + residual
                elif method == "tea_residual":
                    estimated = cache.head(images, t, residual=residual)
                elif method == "spectrum":
                    estimated = cache.head(images, t, features=forecaster(history, t))
                else:
                    estimated = exact
                partial.append(t)
            endpoint = cache.guide(estimated)
        state = step(state, endpoint, t, following)
    assert len(full) == len(indices) and len(full) + len(partial) == 31
    return state, full, partial


def run(args):
    prior = json.loads((args.midpoints / "metadata.json").read_text(encoding="utf8"))
    reference = json.loads((args.fine / "metadata.json").read_text(encoding="utf8"))
    lock = json.loads(args.monotone_lock.read_text(encoding="utf8"))
    assert prior["weight_sha256"] == reference["weight_sha256"] == lock["weight_sha256"] == CHECKPOINT_SHA
    assert prior["labels"] == reference["labels"] == [list(pair) for pair in LABELS]
    assert [row["seed"] for row in prior["runs"]] == list(SEEDS) and reference["seeds"] == list(SEEDS[1:])
    records = []
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, code_sha = load_model(args.checkpoint_dir)
    assert code_sha == prior["code_sha256"] == reference["model_code_sha256"]
    labels = torch.tensor([value for value, _ in LABELS], device="cuda")
    cache = JiTBranchCache(model, labels)
    try:
        with torch.inference_mode():
            for seed in SEEDS:
                with np.load(args.midpoints / f"midpoint-{seed}.npz") as stored:
                    state = torch.from_numpy(stored["state"]).cuda()
                    endpoint = torch.from_numpy(stored["endpoint"]).cuda()
                tensor = torch.randn(state.shape, generator=torch.Generator().manual_seed(seed)).cuda()
                for i, t in enumerate(GRID[:16]):
                    old, _ = predict_endpoint(model, tensor, labels, t, CFG)
                    previous = (old-tensor)/max(1-t, .05)
                    tensor = step(tensor, old, t, GRID[i+1])
                torch.testing.assert_close(tensor, state, rtol=0, atol=1e-6)
                picture_set, plans = {}, {}

                def record(name, final, full, partial, start, mode):
                    torch.cuda.synchronize()
                    assert torch.isfinite(final).all()
                    picture_set[name] = as_image(final)
                    plans[name] = dict(s=(full or TAIL_GRID[1:])[0], total_nfe=PREFIX_NFE+2*len(full),
                                       full_times=list(full), reused_times=list(partial), mode=mode,
                                       batch_gpu_seconds=perf_counter()-start,
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated())

                def begin():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    return perf_counter()

                # Decode a real final hidden state through the partial output head and compare both CFG branches.
                inputs = torch.cat((state, state))
                exact, _, hidden = cache.trunk(inputs, ANCHOR)
                torch.testing.assert_close(cache.head(inputs, ANCHOR, features=hidden).float(), exact, rtol=0, atol=0)
                torch.testing.assert_close(cache.guide(exact), endpoint, rtol=0, atol=0)

                start = begin()
                dense = state
                pred = endpoint
                for i, (t, following) in enumerate(zip(TAIL_GRID[:-1], TAIL_GRID[1:])):
                    if i:
                        pred, _ = predict_endpoint(model, dense, labels, t, CFG)
                    dense = step(dense, pred, t, following)
                record("dense_euler", dense, TAIL_GRID[1:-1], (), start, "complete")
                old_row = next(row for row in prior["runs"] if row["seed"] == seed)
                with np.load(args.midpoints / old_row["file"]) as old:
                    np.testing.assert_array_equal(picture_set["dense_euler"], old["reference_half"])
                    if seed == SEEDS[0]:
                        picture_set["reference"] = old["reference"]
                        picture_set["reference_half"] = old["reference_half"]
                if seed != SEEDS[0]:
                    picture_set["reference"] = np.load(args.fine / f"ref-16-seed-{seed}.npy")
                    picture_set["reference_half"] = np.load(args.fine / f"ref-8-seed-{seed}.npy")

                def velocity_at(x, t):
                    y, calls = predict_endpoint(model, x, labels, t, CFG)
                    return (y-x)/max(1-t, .05), calls

                profile = lock["profile"]
                for budget in BUDGETS:
                    indices = refresh_indices(budget)
                    grid = np.interp(np.linspace(0., 1., budget+2), profile["cumulative"], profile["nodes"]).tolist()
                    start = begin()
                    last, trace = integrate(state, (endpoint-state)/(1-ANCHOR), previous, grid,
                                            ["ab2"]*(budget+1), velocity_at)
                    assert len(trace) == budget and sum(row["nfe"] for row in trace) == 2*budget
                    record(f"ab2_density_{budget}", last, [row["t"] for row in trace], (), start, "complete")
                    if budget == 15:
                        with np.load(args.monotone / f"seed-{seed}.npz") as old:
                            np.testing.assert_array_equal(picture_set[f"ab2_density_{budget}"], old["ab2_velocity_density"])
                    for method in METHODS:
                        start = begin()
                        last, full, partial = sample_cache(cache, state, endpoint, method, indices)
                        record(f"{method}_{budget}", last, full, partial, start, "fixed_refresh")
                file = f"seed-{seed}.npz"
                np.savez(args.out / file, **picture_set)
                records.append(dict(file=file, seed=seed, t=ANCHOR, candidate_plans=plans,
                                    split="calibration" if seed == SEEDS[0] else "holdout"))
                print(f"JiT cache seed {seed}: {len(plans)} arms and reference checks passed", flush=True)
    finally:
        cache.close()
    meta = dict(labels=LABELS, runs=records, cfg=CFG, weight_sha256=CHECKPOINT_SHA, code_sha256=code_sha,
                device=torch.cuda.get_device_name(), torch=torch.__version__, fixed_refresh_budgets=BUDGETS,
                tail_grid=TAIL_GRID)
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "midpoints", "fine", "monotone", "monotone-lock", "checkpoint-dir"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    run(parser.parse_args())
