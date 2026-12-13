"""Compare a state-conditioned query with a single offset at each anchor."""
import sys
from pathlib import Path

import numpy as np

from time_branches import (ANCHORS, OFFSETS, forward_euler, images, interval, load_models,
                           prefixes, predict, save, torch)


@torch.inference_mode()
def run(weights, prior, out):
    torch.set_num_threads(2)
    data, _ = images("t10k")
    permutations = torch.randperm(len(data), generator=torch.Generator().manual_seed(147000))
    batches = data[permutations[:16*192]].reshape(16, 192, 784)
    samples = {anchor: [] for anchor in ANCHORS}
    for model_seed, model, _ in load_models(weights, prior):
        for i, batch in enumerate(batches):
            noise = torch.randn(batch[:96].shape, generator=torch.Generator().manual_seed(147100+i))
            target = forward_euler(model, noise, tuple(j/64 for j in range(64)))
            for anchor, state in prefixes(model, noise).items():
                progress = 1 - (state*noise).sum(1) / noise.square().sum(1)
                error = [((predict(model, state, anchor+offset)-target).square().mean(1)).numpy()
                         for offset in OFFSETS]
                samples[anchor].append((i, model_seed, progress.numpy(), np.stack(error, axis=-1)))
    rows, summary = [], []
    for anchor, group in samples.items():
        cal = [r for r in group if r[0] < 4]
        progress = np.concatenate([r[2] for r in cal])
        errors = np.concatenate([r[3] for r in cal])
        median = np.median(progress)
        shared = errors.mean(0).argmin()
        low = errors[progress <= median].mean(0).argmin()
        high = errors[progress > median].mean(0).argmin()
        paired = []
        for i, seed, progress, errors in group:
            if i < 4:
                continue
            fixed = errors[:, shared].mean()
            chosen = errors[np.arange(len(progress)), np.where(progress <= median, low, high)].mean()
            rows.append(dict(time=anchor, seed=147100+i, model=seed, shared=fixed, conditioned=chosen))
            paired.append(chosen-fixed)
        summary.append(dict(time=anchor, threshold=median, shared_offset=OFFSETS[shared],
                            low_offset=OFFSETS[low], high_offset=OFFSETS[high],
                            **interval(np.array(paired).reshape(3,12))))
    out.mkdir(parents=True, exist_ok=False)
    save(out / "paired.csv", rows)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
