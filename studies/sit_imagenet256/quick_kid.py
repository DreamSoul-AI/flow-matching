"""CPU-only KID x1000 on ADM pool_3, using a fixed ImageNet reference subset."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"

import numpy as np

from evaluate_imagenet import ADM, HASHES, REFERENCE, verify


SEED = 20261213
N_REAL = 256
CACHE = ADM / f"kid-pool3-{N_REAL}-{SEED}.npz"


def kid(x, y):
    """Return unbiased cubic MMD² and delete-one scores for each sample set."""
    n, m = len(x), len(y)
    if min(n, m) < 3:
        raise ValueError("Jackknife needs at least three samples per set")

    def kernel(a, b):
        return (1 + (a @ b.T) / a.shape[1]) ** 3

    def within(a):
        size = len(a)
        gram = kernel(a, a)
        np.fill_diagonal(gram, 0)
        rows = gram.sum(axis=1)
        total = rows.sum()
        return total / (size * (size - 1)), (total - 2 * rows) / ((size - 1) * (size - 2))

    xx, omit_x = within(x)
    yy, omit_y = within(y)
    xy = kernel(x, y)
    total = xy.sum()
    score = xx + yy - 2 * xy.mean()
    leave_x = omit_x + yy - 2 * (total - xy.sum(axis=1)) / ((n - 1) * m)
    leave_y = xx + omit_y - 2 * (total - xy.sum(axis=0)) / (n * (m - 1))
    return 1000 * score, 1000 * leave_x, 1000 * leave_y


def paired_se(result, baseline):
    """Delete the same generated row or real row from both methods each time."""
    def variance(d):
        return (len(d) - 1) * np.var(d)

    return np.sqrt(variance(result[1] - baseline[1]) + variance(result[2] - baseline[2]))


def real_features(extract):
    indices = np.random.default_rng(SEED).permutation(10000)[:N_REAL]
    hashes = np.array(list(HASHES.values()))
    if CACHE.exists():
        with np.load(CACHE) as cache:
            if not np.array_equal(cache["indices"], indices) or not np.array_equal(cache["hashes"], hashes):
                raise ValueError("Stale KID reference cache")
            features = cache["features"]
            if features.shape != (N_REAL, 2048) or not np.isfinite(features).all():
                raise ValueError("Invalid KID reference cache")
            return features

    # Stream only the selected images into memory instead of unpacking the 2 GB array.
    images = np.empty((N_REAL, 256, 256, 3), dtype=np.uint8)
    with zipfile.ZipFile(REFERENCE) as archive, archive.open("arr_0.npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected ADM image header")
        shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != (10000, 256, 256, 3) or order or dtype != np.uint8:
            raise ValueError("Unexpected ADM image layout")
        offset = stream.tell()
        for i in np.argsort(indices):
            stream.seek(offset + int(indices[i]) * images[i].nbytes)
            if stream.readinto(images[i]) != images[i].nbytes:
                raise EOFError("Truncated ADM sample")
    features = extract(images)
    with CACHE.open("xb") as f:
        np.savez(f, indices=indices, hashes=hashes, features=features)
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    output = run / "kid.json"
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((run / "complete.json").read_text(encoding="utf-8"))
    n, names = meta["n"], meta["methods"]
    if not isinstance(n, int) or not 3 <= n <= 4096:
        raise ValueError("Quick comparison supports 3 to 4096 samples")
    if (not isinstance(names, list) or "euler" not in names or len(set(names)) != len(names)
            or not all(re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in names)):
        raise ValueError("Expected distinct method names including euler")
    for path, expected in HASHES.items():
        verify(path, expected)
    spec = importlib.util.spec_from_file_location("adm", ADM / "evaluator.py")
    adm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adm)
    adm.INCEPTION_V3_PATH = str(ADM / "classify_image_graph_def.pb")
    tf = adm.tf
    config = tf.ConfigProto(intra_op_parallelism_threads=4, inter_op_parallelism_threads=1,
                            device_count={"GPU": 0})
    results = {}
    with tf.Session(graph=tf.Graph(), config=config) as session:
        ev = adm.Evaluator(session)

        def extract(images):
            features = np.empty((len(images), 2048), dtype=np.float64)
            for i in range(0, len(images), 8):
                batch = images[i:i + 8].astype(np.float32)
                pool = session.run(ev.pool_features, {ev.image_input: batch})
                features[i:i + len(batch)] = pool.reshape(len(batch), 2048)
            if not np.isfinite(features).all():
                raise ValueError("Nonfinite pool_3 features")
            return features

        real = real_features(extract)
        for name in names:
            images = np.load(run / (name + ".npy"), mmap_mode="r")
            if images.shape != (n, 256, 256, 3) or images.dtype != np.uint8:
                raise ValueError(f"Invalid RGB batch for {name}")
            results[name] = kid(extract(images), real)

    baseline = results["euler"]
    scores = {name: dict(kid_x1000=result[0], delta_vs_euler_x1000=result[0] - baseline[0],
                         paired_jackknife_se_x1000=paired_se(result, baseline))
              for name, result in results.items()}
    report = dict(n=n, n_real=N_REAL, real_seed=SEED, seed=meta.get("seed"), k=meta.get("k"),
                  cfg=meta.get("cfg"), sha256={p.name: h for p, h in HASHES.items()},
                  scores=scores, note="Exploratory only. SE assumes paired rows and independent draws.")
    payload = json.dumps(report, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as f:
        f.write(payload)
    print(payload)


if __name__ == "__main__":
    main()
