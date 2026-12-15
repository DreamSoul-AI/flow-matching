"""Controlled JiT ImageNet256 FID comparison, with separate generation and CPU scoring."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path(__file__).with_name("fid_ab2_protocol.json")
BASELINE, TAYLOR = "ab2_density", "taylor_ab2_measured_history"
STAGES = ("5k", "50k")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def write_json(path, data):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def schedule(protocol, stage):
    classes = protocol["classes"]
    first = protocol["first_noise_seed"]
    size = classes * protocol["samples_per_class"][stage]
    return [(i % classes, first + i) for i in range(size)]


def grids(protocol):
    path = ROOT / protocol["grid_file"]
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    # The archived grid was saved on Windows. Git may check it out with LF.
    digest = hashlib.sha256(payload.replace(b"\n", b"\r\n")).hexdigest()
    if digest != protocol["grid_sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    coarse = json.loads(payload)["plans"]["ab2_velocity_density"]["grid"]
    if len(coarse) != 17 or coarse[0] != .5 or coarse[-1] != 1:
        raise ValueError("Unexpected nonuniform AB2 grid")
    dense = [coarse[0]]
    for left, right in zip(coarse[:-1], coarse[1:], strict=True):
        dense.extend(((left + right) / 2, right))
    if any(not a < b for a, b in zip(dense, dense[1:])):
        raise ValueError("The grid must be strictly increasing")
    return coarse, dense


def manifest(protocol, stage):
    coarse, dense = grids(protocol)
    prefix = [i / 32 for i in range(17)]
    suffix = coarse[1:-1]
    canonical_protocol = PROTOCOL.read_bytes().replace(b"\r\n", b"\n")
    return dict(protocol_sha256=hashlib.sha256(canonical_protocol).hexdigest(),
                stage=stage, n=len(schedule(protocol, stage)),
                torch_noise="CPU torch.Generator, float32 standard normal, per image",
                classes=protocol["classes"], samples_per_class=protocol["samples_per_class"][stage],
                first_noise_seed=protocol["first_noise_seed"], arms=protocol["arms"], cfg=protocol["cfg"],
                batch=protocol["batch"], prefix_queries=prefix, prefix_branch_nfe=30,
                suffix_queries=suffix, suffix_branch_nfe=30, total_branch_nfe_per_arm=60,
                full_network_batch_calls_per_arm=len(prefix) + len(suffix), shared_prefix=True,
                taylor_partial_queries=dense[1::2], model=protocol["model"])


def batches(protocol, stage, out):
    pairs = schedule(protocol, stage)
    batch = protocol["batch"]
    for start in range(0, len(pairs), batch):
        labels, seeds = zip(*pairs[start:start + batch])
        yield out / f"images-{start:05d}.npz", labels, seeds


def inspect_batch(data, labels, seeds, expected_batch, np):
    if not (np.array_equal(data["labels"], labels) and np.array_equal(data["seeds"], seeds)):
        raise ValueError("Batch does not match the locked label and seed schedule")
    timings = data["seconds"]
    if timings.shape != (3,) or not np.isfinite(timings).all() or (timings < 0).any():
        raise ValueError("Invalid timing receipt")
    if (not np.array_equal(data["calls"], [expected_batch["prefix_branch_nfe"],
                                          expected_batch["suffix_branch_nfe"],
                                          expected_batch["suffix_branch_nfe"]])
            or not np.array_equal(data["full_times"], expected_batch["suffix_queries"])
            or not np.array_equal(data["partial_times"], expected_batch["taylor_partial_queries"])
            or data["taylor_fallback_steps"].item() != 1):
        raise ValueError("Batch did not match the locked query budget or fallback")
    for arm in expected_batch["arms"]:
        if data[arm].dtype != np.uint8 or data[arm].shape != (len(labels), 256, 256, 3):
            raise ValueError(f"Malformed image batch: {arm}")
    return timings


def run_arms(cache, middle, coarse, dense):
    from cache_ab2_composition import cache_tail
    from monotone_baseline_preflight import integrate
    from preview_endpoints import predict_endpoint
    import torch

    state, _, history = middle
    labels = cache.labels[:cache.batch]

    def velocity_at(x, t):
        endpoint, nfe = predict_endpoint(cache.model, x, labels, t, 3)
        return (endpoint - x) / max(1 - t, .05), nfe

    started = perf_counter()
    baseline, trace = integrate(state, cache.guide(history[-1][2]), cache.guide(history[-2][2]),
                                coarse, ["ab2"] * (len(coarse) - 1), velocity_at)
    torch.cuda.synchronize()
    baseline_seconds = perf_counter() - started
    taylor, cached = cache_tail(cache, middle, dense, "taylor", ab2=True, true_history=True, order=2)
    suffix = coarse[1:-1]
    if ([row["t"] for row in trace] != suffix or any(row["nfe"] != 2 for row in trace)
            or cached["full_times"] != suffix or cached["total_nfe"] != 60
            or cached["cached_times"] != dense[1::2]):
        raise RuntimeError("Sampler did not execute the locked queries")
    if not (torch.isfinite(baseline).all() and torch.isfinite(taylor).all()):
        raise RuntimeError("Sampler generated nonfinite values")
    return baseline, taylor, baseline_seconds, cached


def generate(protocol, stage, out):
    import torch
    import numpy as np
    from cache_ab2_composition import CFG, midpoint_from_noise
    from cache_refresh_benchmark import JiTBranchCache
    from preview_endpoints import CHECKPOINT_SHA, as_image, load_model

    if CFG != protocol["cfg"] or CHECKPOINT_SHA != protocol["model"]["jit-b-16.safetensors"]:
        raise ValueError("Sampler CFG or checkpoint does not match the protocol")
    coarse, dense = grids(protocol)
    expected = manifest(protocol, stage)
    model_dir = ROOT / protocol["model"]["directory"]
    for name in ("jit_transformer_2d.py", "config.json"):
        check_hash(model_dir / name, protocol["model"][name])
    expected["runtime"] = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "manifest.json"
    if lock.exists():
        if read_json(lock) != expected:
            raise ValueError("Existing output does not match this run")
    elif any(out.iterdir()):
        raise ValueError("Expected an empty output directory")
    else:
        write_json(lock, expected)
    model, _ = load_model(model_dir)
    clock, per_batch_seconds = perf_counter(), []
    with torch.inference_mode():
        for path, labels, seeds in batches(protocol, stage, out):
            if path.exists():
                with np.load(path) as data:
                    per_batch_seconds.append(inspect_batch(data, labels, seeds, expected, np))
                continue
            noise = torch.stack([torch.randn((3, 256, 256), dtype=torch.float32,
                                            generator=torch.Generator().manual_seed(seed)) for seed in seeds]).cuda()
            cache = JiTBranchCache(model, torch.tensor(labels, device="cuda"))
            try:
                started = perf_counter()
                middle = midpoint_from_noise(cache, noise)
                torch.cuda.synchronize()
                prefix_seconds = perf_counter() - started
                ab2, taylor, ab2_seconds, cached = run_arms(cache, middle, coarse, dense)
            finally:
                cache.close()
            images = {BASELINE: as_image(ab2), TAYLOR: as_image(taylor)}
            timings = [prefix_seconds, ab2_seconds, cached["seconds"]]
            pending = path.with_suffix(".partial")
            with pending.open("wb") as handle:
                np.savez(handle, labels=labels, seeds=seeds, seconds=timings, calls=[30, 30, 30],
                         full_times=cached["full_times"], partial_times=cached["cached_times"],
                         taylor_fallback_steps=cached["early_extrapolator_fallback_steps"], **images)
            with np.load(pending) as data:
                per_batch_seconds.append(inspect_batch(data, labels, seeds, expected, np))
            pending.replace(path)
            print(f"Saved {path.name}", flush=True)
    write_json(out / "complete.json", dict(n=expected["n"], batches=len(per_batch_seconds),
               summed_batch_seconds=dict(zip(("shared_prefix", BASELINE, TAYLOR), np.sum(per_batch_seconds, 0).tolist())),
               final_invocation_seconds=perf_counter() - clock))


def evaluator_session(adm):
    tf = adm.tf
    settings = tf.ConfigProto(device_count={"GPU": 0}, intra_op_parallelism_threads=4, inter_op_parallelism_threads=1)
    return tf.Session(graph=tf.Graph(), config=settings)


def real_stats(adm, np):
    from evaluate_imagenet import HASHES, REFERENCE, verify

    verify(REFERENCE, HASHES[REFERENCE])
    with np.load(REFERENCE) as reference:
        mu, sigma = reference["mu"], reference["sigma"]
    if mu.shape != (2048,) or sigma.shape != (2048, 2048) or not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
        raise ValueError("Invalid real ImageNet statistics")
    return adm.FIDStatistics(mu, sigma), HASHES[REFERENCE]


def pool(session, model, images, np):
    pooled = session.run(model.pool_features, {model.image_input: images.astype(np.float32)}).reshape(len(images), 2048)
    if not np.isfinite(pooled).all():
        raise ValueError("Found nonfinite Inception features")
    return pooled


def preflight(protocol, out):
    from score_next_query import load_evaluator
    import numpy as np

    for name, expected in protocol["model"].items():
        if name != "directory":
            check_hash(ROOT / protocol["model"]["directory"] / name, expected)
    pilot, formal = (schedule(protocol, stage) for stage in STAGES)
    if pilot != formal[:len(pilot)] or len({seed for _, seed in formal}) != len(formal):
        raise ValueError("Invalid sample schedule")
    for schedule_rows, repetitions in ((pilot, 5), (formal, 50)):
        counts = np.bincount([label for label, _ in schedule_rows], minlength=1000)
        np.testing.assert_array_equal(counts, np.full(1000, repetitions))
    plans = {stage: manifest(protocol, stage) for stage in STAGES}
    if not all(len(plan["suffix_queries"]) == 15 and len(plan["taylor_partial_queries"]) == 16
               for plan in plans.values()):
        raise ValueError("Unexpected query structure")
    adm = load_evaluator()
    _, ref_hash = real_stats(adm, np)
    with np.load(ROOT / protocol["cpu_fixture"]) as fixture, evaluator_session(adm) as session:
        model = adm.Evaluator(session)
        images = fixture[BASELINE][:2]
        cached_images = fixture[TAYLOR][:2]
        first = pool(session, model, images, np)
        second = pool(session, model, images, np)
        np.testing.assert_array_equal(first, second)
        pool(session, model, cached_images, np)
        plan = plans["5k"]
        labels, seeds = zip(*pilot[:2])
        batch = {BASELINE: images, TAYLOR: cached_images, "labels": labels, "seeds": seeds,
                 "calls": [30, 30, 30], "seconds": np.zeros(3), "full_times": plan["suffix_queries"],
                 "partial_times": plan["taylor_partial_queries"], "taylor_fallback_steps": np.array(1)}
        inspect_batch(batch, labels, seeds, plan, np)
        batch["calls"] = [30, 30, 32]
        with np.testing.assert_raises(ValueError):
            inspect_batch(batch, labels, seeds, plan, np)
        diagonal = adm.FIDStatistics(np.array([.25, -.5]), np.diag([1., 4.]))
        translated = adm.FIDStatistics(np.array([1.25, -.5]), np.diag([1., 4.]))
        np.testing.assert_allclose(diagonal.frechet_distance(translated), 1., atol=1e-10, rtol=0)
    report = dict(plans=plans, real_reference_sha256=ref_hash, fixture_pool_shape=list(first.shape),
                  fixture_pool_repeat_exact=True, fixture_rejected_extra_query=True,
                  synthetic_fid_expected=1, cpu_only=True,
                  generated_images=0, measured_imagenet_fid=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    print(f"CPU preflight passed. Receipt: {out}")


def score(protocol, stage, out):
    from score_next_query import load_evaluator
    import numpy as np

    expected = manifest(protocol, stage)
    recorded = read_json(out / "manifest.json")
    complete = read_json(out / "complete.json")
    if any(recorded.get(key) != value for key, value in expected.items()) or complete["n"] != expected["n"]:
        raise ValueError("Run does not match the requested protocol and stage")
    shards = list(batches(protocol, stage, out))
    if complete["batches"] != len(shards) or {path for path, _, _ in shards} != set(out.glob("images-*.npz")):
        raise ValueError("Missing or unexpected shards")
    adm = load_evaluator()
    real, ref_hash = real_stats(adm, np)
    values = {}
    started = perf_counter()
    with evaluator_session(adm) as session:
        model = adm.Evaluator(session)
        features = np.empty((expected["n"], 2048), dtype=np.float32)
        for arm in expected["arms"]:
            offset = 0
            for path, labels, seeds in shards:
                with np.load(path) as data:
                    if arm == BASELINE:
                        inspect_batch(data, labels, seeds, expected, np)
                    features[offset:offset + len(labels)] = pool(session, model, data[arm], np)
                offset += len(labels)
            values[arm] = float(model.compute_statistics(features).frechet_distance(real))
    write_json(out / "fid.json", dict(stage=stage, n=expected["n"], evaluator="ADM ImageNet256 pool_3",
               real_reference_sha256=ref_hash, fid_vs_real=values, delta_taylor_minus_ab2=values[TAYLOR]-values[BASELINE],
               scores_seconds=perf_counter()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight").add_argument("out", type=Path)
    for name in ("generate", "score"):
        command = commands.add_parser(name)
        command.add_argument("stage", choices=STAGES)
        command.add_argument("out", type=Path)
    args = parser.parse_args()
    protocol = read_json(PROTOCOL)
    if args.command == "preflight":
        preflight(protocol, args.out)
    elif args.command == "generate":
        generate(protocol, args.stage, args.out)
    else:
        score(protocol, args.stage, args.out)


if __name__ == "__main__":
    main()
