"""Fresh holdout for calibration density on the difficult multimodal fields."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from eval_clock_mmd import dump
from probe_exact_time_posterior_2d import FlowMLP
from timeprime_mle_benchmark import FIT, SAMPLE_COUNT, VALIDATE, dataset, noise, select
from timeprime_precision import local_affine, reference_endpoint, sampled_states, time_from_reference_direction


FRESH = tuple(range(164128, 164136))
EXTRA = 24576


def metrics(split, estimate, subset):
    oracle = 1 / split["scale"]
    active = oracle < .999 if subset == "changed" else np.ones(len(oracle), dtype=bool)
    err = abs(estimate[active] - oracle[active])
    scale = 1 / estimate[active]
    endpoint = (scale**2 * split["disp_sq"][active] - 2 * scale * split["dot"][active]
                + split["truth_sq"][active])
    return dict(n=int(active.sum()), mae=err.mean(), p90=np.quantile(err, .9), hit_001=np.mean(err <= .01),
                hit_002=np.mean(err <= .02), endpoint_mse=np.maximum(endpoint, 0).mean())


def main(args):
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    prior = json.loads(args.first_run.read_text(encoding="utf8"))
    assert not set(FRESH).intersection((*FIT, *VALIDATE, *prior["test"]))
    sparse_x = noise(FIT)
    extra_x = np.random.default_rng(165500).standard_normal((EXTRA, 2))
    calibration = np.concatenate((sparse_x, extra_x))
    eval_seeds = (*VALIDATE, *FRESH)
    evaluation_x = noise(eval_seeds)
    validation_count = len(VALIDATE) * SAMPLE_COUNT
    results, lock = [], {}
    for name in ("eight_modes", "grid9"):
        ends, gap_fit = reference_endpoint(name, calibration)
        ref, gap_eval = reference_endpoint(name, evaluation_x)
        lock[name] = dict(reference_gap_fit=gap_fit, reference_gap_eval=gap_eval, models={})
        site_counts = {"sparse": len(sparse_x), "dense": len(calibration)}
        interpolants = {key: local_affine(calibration[:n], (ends-calibration)[:n], evaluation_x)
                        for key, n in site_counts.items()}
        for seed, source in prior["models"].items():
            if source["dataset"] != name:
                continue
            path = Path(source["weights"])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
            weights = torch.load(path, map_location="cpu", weights_only=True)
            assert weights["dataset"] == name and weights["target"] == "paired_x1_vector"
            predictor = FlowMLP(weights["hidden"])
            predictor.load_state_dict(weights["weights"])
            predictor.eval().requires_grad_(False)
            data = dataset(sampled_states(predictor, evaluation_x), evaluation_x, ref, eval_seeds)
            val = select(data, VALIDATE)
            test = select(data, FRESH)
            lock[name]["models"][seed] = {}
            for key, choices in interpolants.items():
                val_estimates = {k: time_from_reference_direction(val, pred[:validation_count])
                                 for k, pred in choices.items()}
                scores = {k: metrics(val, est, "changed")["mae"] for k, est in val_estimates.items()}
                chosen = min(scores, key=scores.get)
                lock[name]["models"][seed][key] = dict(chosen=chosen, validation_mae=scores)
                prediction = time_from_reference_direction(test, choices[chosen][validation_count:])
                for subset in ("all", "changed"):
                    estimates = metrics(test, prediction, subset)
                    results.append(dict(dataset=name, model=seed, calibration=key, sites=site_counts[key],
                                        subset=subset, **estimates))
                print(f"{name} {seed} {key}: changed-sample p90 {estimates['p90']:.6f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "density.csv", results)
    meta = dict(first_run=str(args.first_run), sparse_seeds=FIT, extra_seed=165500, extra_count=EXTRA,
                validation=VALIDATE, test=FRESH, lock=lock, runtime_s=time.perf_counter()-t0)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first-run", type=Path, required=True)
    main(parser.parse_args())
