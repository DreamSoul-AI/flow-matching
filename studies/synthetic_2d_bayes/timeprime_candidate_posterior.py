"""Learn candidate-time probability curves, including disconnected paths and no match."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn

from benchmark_fields import FIELDS, RADIAL, field_for
from eval_clock_mmd import dump
from low_nfe_ring import load_field
from probe_exact_time_posterior_2d import FlowMLP
from timeprime_mle_benchmark import STEPS as QUERY_STEPS, learned_ring
from timeprime_precision import sampled_states


DATA = FIELDS
BINS = 64
STEPS = 128
SIZE = 192
FIT = tuple(range(166100, 166106))
VALIDATION = (166106, 166107)
TEST = tuple(range(166108, 166112))
SEEDS = (*FIT, *VALIDATION, *TEST)
UPDATES = (350, 700, 1050)
RELATIVE_RADIUS = .02
TOP = 10


def reference_path(name, origin, steps):
    radial = name in RADIAL
    state = np.linalg.norm(origin, axis=1, keepdims=True) if radial else origin.copy()
    direction = origin / state if radial else None
    field = field_for(name)
    states = [state]
    h = 1 / steps
    for index in range(steps):
        t = np.full(len(state), index * h)
        k1 = field(state, t)
        k2 = field(state + h * k1 / 2, t + h / 2)
        k3 = field(state + h * k2 / 2, t + h / 2)
        k4 = field(state + h * k3, np.minimum(t + h, 1 - 1e-7))
        state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        states.append(state)
    path = np.stack(states, axis=1)
    return path * direction[:, None, :] if radial else path


def oracle_mass(paths, observed, bins=BINS):
    """Uniform time prior and uniform spatial tolerance ball, integrated per linear segment."""
    segment = np.diff(paths, axis=1)
    lengths = np.linalg.norm(segment, axis=2)
    radius = RELATIVE_RADIUS * lengths.sum(1, keepdims=True)
    delta = observed[:, None, :] - paths[:, :-1]
    dot = np.sum(delta * segment, axis=2)
    length_sq = lengths**2
    delta_sq = np.sum(delta**2, axis=2)
    moving = length_sq > 1e-18
    center = np.divide(dot, length_sq, out=np.zeros_like(dot), where=moving)
    perpendicular_sq = np.maximum(delta_sq - dot * center, 0)
    difference = radius**2 - perpendicular_sq
    half = np.sqrt(np.divide(np.maximum(difference, 0), length_sq,
                             out=np.zeros_like(difference), where=moving))
    overlap = np.maximum(np.minimum(1, center + half) - np.maximum(0, center - half), 0)
    overlap = np.where(moving, overlap, delta_sq <= radius**2)
    mass = overlap.reshape(len(paths), bins, -1).sum(2)
    total = mass.sum(1, keepdims=True)
    probs = np.divide(mass, total, out=np.zeros_like(mass), where=total > 0)
    return np.column_stack((probs, total[:, 0] == 0)).astype(np.float32)


def features(name, origin, predicted, time, current=None):
    if name in RADIAL:
        radius = np.linalg.norm(origin, axis=1, keepdims=True)
        direction = origin / radius
        along = (predicted * direction).sum(1, keepdims=True)
        away = np.linalg.norm(predicted - along * direction, axis=1)
        blocks = [radius, along, away]
        if current is not None:
            blocks.append((current * direction).sum(1))
    else:
        blocks = [origin, predicted]
        if current is not None:
            blocks.append(current)
    return np.column_stack((*blocks, time)).astype(np.float32)


def records(name, origin, paths, samples, with_current_state):
    observed, enhanced = [], []
    seeds = np.repeat(SEEDS, SIZE)
    rng = np.random.default_rng(166231)
    for step, state, prediction in samples:
        t = np.full(len(origin), step / QUERY_STEPS)
        current = state if with_current_state else None
        observed.append((features(name, origin, prediction, t, current), oracle_mass(paths, prediction), seeds))
        idx = rng.integers(paths.shape[1], size=len(origin))
        probe = paths[np.arange(len(origin)), idx]
        enhanced.append((features(name, origin, probe, t, current), oracle_mass(paths, probe), seeds))
    return [tuple(np.concatenate(components) for components in zip(*group)) for group in (observed, enhanced)]


class CandidateModel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.candidate = nn.Sequential(nn.Linear(73, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 1))
        self.missing = nn.Linear(64, 1)
        self.register_buffer("frequency", 2 * torch.pi * torch.tensor([1., 2., 4., 8.]))

    def forward(self, x, times, widths):
        encoded = self.encoder(x)
        angle = times[:, None] * self.frequency
        time_feature = torch.cat((times[:, None], angle.sin(), angle.cos()), dim=1)
        joined = torch.cat((encoded[:, None].expand(-1, len(times), -1),
                            time_feature[None].expand(len(x), -1, -1)), dim=2)
        score = self.candidate(joined).squeeze(-1) + widths.log()
        return torch.cat((score, self.missing(encoded)), dim=1)


def candidates(bins):
    return (torch.arange(bins, dtype=torch.float32) + .5) / bins, torch.full((bins,), 1 / bins)


def pick(records, seeds):
    x, y, ids = records
    chosen = np.isin(ids, seeds)
    return x[chosen], y[chosen]


def train(actual, probes):
    raw_a, target_a = pick(actual, FIT)
    raw_p, target_p = pick(probes, FIT)
    mean, std = raw_a.mean(0), np.maximum(raw_a.std(0), .03)
    inputs = tuple(torch.from_numpy((raw - mean) / std) for raw in (raw_a, raw_p))
    targets = tuple(torch.from_numpy(y) for y in (target_a, target_p))
    validation = [(torch.from_numpy((raw - mean) / std), torch.from_numpy(y))
                  for raw, y in (pick(actual, VALIDATION), pick(probes, VALIDATION))]
    torch.manual_seed(166200)
    rng = torch.Generator().manual_seed(166201)
    model = CandidateModel(len(mean))
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    times, widths = candidates(BINS)
    scores = {}
    best = float("inf")
    for step in range(1, UPDATES[-1] + 1):
        index = [torch.randint(len(inputs[i]), (48 if i == 0 else 16,), generator=rng) for i in range(2)]
        x = torch.cat([inputs[i][index[i]] for i in range(2)])
        y = torch.cat([targets[i][index[i]] for i in range(2)])
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x, times, widths), y).backward()
        opt.step()
        if step in UPDATES:
            with torch.inference_mode():
                losses = [float(torch.nn.functional.cross_entropy(model(vx, times, widths), vy))
                          for vx, vy in validation]
            scores[step] = losses
            criterion = .75 * losses[0] + .25 * losses[1]
            if criterion < best:
                best, selected = criterion, step
                checkpoint = copy.deepcopy(model.state_dict())
    model.load_state_dict(checkpoint)
    return model.eval(), mean, std, dict(selected=selected, validation_cross_entropy=scores)


@torch.inference_mode()
def infer(fitted, raw, bins=BINS):
    model, mean, std = fitted
    x = torch.from_numpy((raw - mean) / std)
    logits = torch.cat([model(block, *candidates(bins)) for block in x.split(128)])
    probs = logits.softmax(1).numpy()
    np.testing.assert_allclose(probs.sum(1), 1, atol=2e-6)
    return probs, logits[:, :-1].softmax(1).numpy(), logits.log_softmax(1).numpy()


def branches(y):
    supported = np.flatnonzero(y[:-1] > 0)
    return [group for group in np.split(supported, np.flatnonzero(np.diff(supported) > 2) + 1)
            if len(group) and y[group].sum() >= .05]


def evaluate(name, seed, group, target, probs, conditional, log_probs, prior):
    n = len(target)
    missing = target[:, -1] == 1
    ranks = rankdata(probs[:, -1])
    neg = (~missing).sum()
    pos = missing.sum()
    auc = (ranks[missing].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else np.nan
    mean = (conditional * np.arange(BINS)).sum(1)
    top = np.argsort(conditional, axis=1)[:, -TOP:]
    lows = np.clip(np.round(mean - (TOP - 1) / 2).astype(int), 0, BINS - TOP)
    contiguous = lows[:, None] + np.arange(TOP)
    found = []
    examples = {}
    for i in np.flatnonzero(~missing):
        groups = branches(target[i])
        if len(groups) < 2:
            continue
        a = all(np.isin(g, top[i]).any() for g in groups)
        b = all(np.isin(g, contiguous[i]).any() for g in groups)
        found.append((a, b))
        if a and not b:
            examples.setdefault("both_covered", i)
        if not a:
            examples.setdefault("branch_missed", i)
    # A conditional time curve is evaluated separately from confidence that a match exists.
    mass = np.take_along_axis(target[:, :-1], top, axis=1).sum(1)
    return dict(dataset=name, model=seed, group=group, n=n, n_missing=int(pos), n_multi=len(found),
                cross_entropy=float(-np.sum(target * log_probs) / n),
                prior_cross_entropy=float(-np.sum(target * np.log(prior)) / n),
                no_match_auc=auc, no_match_brier=np.mean((probs[:, -1] - missing)**2),
                true_mass_top10=mass[~missing].mean() if neg else np.nan,
                multi_hit_top10=np.mean([a for a, b in found]) if found else np.nan,
                multi_hit_contiguous10=np.mean([b for a, b in found]) if found else np.nan), examples


def check_oracle():
    # Straight out and back, with two separated visits, followed by an off-path observation.
    t = np.linspace(0, 1, STEPS + 1)
    radius = np.where(t < .5, 2 * t, 2 - 2 * t)
    path = np.column_stack((radius, np.zeros_like(radius)))[None]
    labels = oracle_mass(np.repeat(path, 2, axis=0), np.array([[.5, 0.], [.5, 1.]]))
    groups = branches(labels[0])
    assert len(groups) == 2
    np.testing.assert_allclose([labels[0, g].sum() for g in groups], [.5, .5], atol=1e-6)
    assert labels[1, -1] == 1


def main(args):
    torch.set_num_threads(2)
    start = time.perf_counter()
    check_oracle()
    source = json.loads(args.precision.read_text(encoding="utf8"))["models"]
    origin = np.concatenate([np.random.default_rng(seed).standard_normal((SIZE, 2)) for seed in SEEDS])
    results, logs, examples = [], {}, []
    args.weights_out.mkdir(parents=True, exist_ok=False)
    for name in args.datasets:
        paths = reference_path(name, origin, STEPS)
        subset = origin[-64:]
        refined = reference_path(name, subset, 2 * STEPS)[:, ::2]
        gap = np.linalg.norm(paths[-64:] - refined, axis=2)
        logs[name] = dict(reference_max_gap=float(gap.max()), reference_rms_gap=float(np.sqrt((gap**2).mean())),
                          models={})
        for seed, model in source.items():
            if model["dataset"] != name:
                continue
            path = Path(model["weights"])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == model["sha256"]
            if name == "ring":
                samples, _, _ = learned_ring(path, origin)
            else:
                raw = torch.load(path, weights_only=True, map_location="cpu")
                endpoint = FlowMLP(raw["hidden"])
                endpoint.load_state_dict(raw["weights"])
                samples = sampled_states(endpoint.eval(), origin)
            actual, probes = records(name, origin, paths, samples, args.with_current_state)
            head, mean, std, lock = train(actual, probes)
            saved = args.weights_out / f"{name}-{seed}.pt"
            torch.save(dict(weights=head.state_dict(), mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                            dataset=name, with_current_state=args.with_current_state, candidates=BINS,
                            tolerance=RELATIVE_RADIUS, frozen_x1=model["sha256"]), saved)
            logs[name]["models"][seed] = dict(frozen_x1=model["sha256"], head=str(saved), **lock)
            for group, observed in (("model_output", actual), ("path_probe", probes)):
                x, y = pick(observed, TEST)
                prior = pick(observed, FIT)[1].mean(0) + 1e-8
                prior /= prior.sum()
                probs, conditional, log_probs = infer((head, mean, std), x)
                row, selected = evaluate(name, seed, group, y, probs, conditional, log_probs, prior)
                results.append(row)
                for outcome, i in selected.items():
                    dense = infer((head, mean, std), x[i:i+1], 2 * BINS)[0][0]
                    for j in range(2 * BINS):
                        examples.append(dict(dataset=name, model=seed, group=group, outcome=outcome, case=i,
                                             time=(j+.5)/(2*BINS), mass_128=dense[j],
                                             oracle_mass_64=y[i, j//2], model_mass_64=probs[i, j//2],
                                             no_match_64=probs[i, -1], no_match_128=dense[-1]))
                print(name, seed, group, "NLL", round(row["cross_entropy"], 4),
                      "multi", row["n_multi"], "coverage", round(row["multi_hit_top10"], 4), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "metrics.csv", results)
    if examples:
        dump(args.out / "example_curves.csv", examples)
    info = dict(input_meta=str(args.precision), fit=FIT, validation=VALIDATION, test=TEST, size=SIZE,
                label_bins=BINS, reference_steps=STEPS, relative_radius=RELATIVE_RADIUS,
                with_current_state=args.with_current_state, models=logs, seconds=time.perf_counter() - start)
    (args.out / "meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--precision", type=Path, required=True)
    parser.add_argument("--weights-out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATA, default=list(DATA))
    parser.add_argument("--with-current-state", action="store_true")
    main(parser.parse_args())
