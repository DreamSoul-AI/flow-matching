"""Choose a monotone grid per budget using frozen MNIST endpoint models."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

from euler_baseline import forward_euler
from evaluate import Endpoint, SEEDS, images, kernel, sample, torch
from separate_times import save


BUDGETS = (4, 8, 16)
SHIFTS = (.25, .5, .75, 1., 1.5, 2., 3.)


def grid(budget, shift):
    u = np.arange(budget, dtype=float) / budget
    return tuple(u / (shift + (1 - shift) * u))


@torch.inference_mode()
def run(weights, prior, out):
    torch.set_num_threads(2)
    data, digest = images("t10k")
    assert json.loads((prior / "eval.json").read_text())["test_sha256"] == digest
    permutation = torch.randperm(len(data), generator=torch.Generator().manual_seed(144000))
    fresh_indices = permutation[8192:8192 + 16 * 96].reshape(16, 96)
    models = []
    for seed in SEEDS:
        path = weights / f"{seed}.pt"
        manifest = json.loads((prior / f"{seed}.json").read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["weights_sha256"]
        model = Endpoint().eval()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["target"] == "paired_x1"
        model.load_state_dict(checkpoint["weights"])
        models.append(model)

    def score(indices, seed, model_seed, model, budget, shift, test):
        target = data[indices]
        initial = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
        schedule = grid(budget, shift)
        calls = []
        hook = model.register_forward_hook(lambda _model, args, _out: calls.append(len(args[0])))
        try:
            output = sample(model, initial, schedule, "euler", seed)
        finally:
            hook.remove()
        assert calls == [len(target)] * budget
        max_delta = None
        if test:
            baseline = forward_euler(model, initial, schedule)
            torch.testing.assert_close(baseline, output, atol=2e-5, rtol=2e-5)
            max_delta = float((baseline - output).abs().max())
        reference = kernel(target, target)
        clipped = output.clamp(-1,1)
        return dict(model=model_seed, seed=seed, budget=budget, shift=shift,
                    raw=float(1000 * (kernel(output, output) + reference - 2 * kernel(output, target))),
                    clip=float(1000 * (kernel(clipped, clipped) + reference - 2 * kernel(clipped, target))),
                    max_euler_delta=max_delta)

    calibration = []
    test_scores = []
    summary = []
    for budget in BUDGETS:
        losses = {}
        for shift in SHIFTS:
            group = [score(fresh_indices[i], 146000+i, model_seed, model, budget, shift, test=False)
                     for model_seed, model in zip(SEEDS, models) for i in range(4)]
            losses[shift] = np.mean([row["raw"] for row in group])
            calibration.extend(group)
        chosen = min(losses, key=losses.get)
        arms = {}
        for name, shift in (("uniform", 1.), ("calibrated", chosen)):
            group = [score(fresh_indices[i], 146000+i, model_seed, model, budget, shift, test=True)
                     for model_seed, model in zip(SEEDS, models) for i in range(4, 16)]
            arms[name] = np.array([[row["raw"], row["clip"]] for row in group]).reshape(3, 12, 2)
            test_scores.extend(dict(method=name, **row) for row in group)
        differences = arms["calibrated"] - arms["uniform"]
        for i, scale in enumerate(("raw", "clip")):
            diff = differences[:, :, i].mean(axis=0)
            width = t.ppf(.975, 11) * diff.std(ddof=1) / np.sqrt(12)
            summary.append(dict(budget=budget, scale=scale, chosen_shift=chosen,
                                uniform=arms["uniform"][:, :, i].mean(),
                                calibrated=arms["calibrated"][:, :, i].mean(),
                                delta=diff.mean(), lo=diff.mean()-width, hi=diff.mean()+width,
                                improved_models=int((differences[:, :, i].mean(axis=1)<0).sum())))
    out.mkdir(parents=True, exist_ok=False)
    save(out / "calibration.csv", calibration)
    save(out / "test.csv", test_scores)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
