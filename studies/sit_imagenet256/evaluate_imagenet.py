"""FID against the verified OpenAI ImageNet 256 reference, with ADM pool_3."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ADM = ROOT / ".tmp/adm"
REFERENCE = ROOT / ".shared/data/ImageNet/ADM/VIRTUAL_imagenet256_labeled.npz"
HASHES = {
    REFERENCE: "b32732719497e42660a9affb4a966068cba0855ac449b82015e34ec376d20758",
    ADM / "evaluator.py": "c8f10ab1406c45d105d7f5b347e5be06c118bd2ddef1c54789c263ebae7f1ca7",
    ADM / "classify_image_graph_def.pb": "009d6814d1bc560d4e7b236e170e9b2d5ca6f4b57bd8037f6db05776204415c6",
}


def verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    meta = json.loads((run / "complete.json").read_text(encoding="utf-8"))
    n = meta["n"]
    labels = meta["labels"]
    if not 2 <= n <= 50000 or len(labels) != n or not all(0 <= c < 1000 for c in labels):
        raise ValueError("Invalid ImageNet sample manifest")
    if n == 50000 and not np.all(np.bincount(labels, minlength=1000) == 50):
        raise ValueError("Expected 50 images per class")
    for path, expected in HASHES.items():
        verify(path, expected)
    spec = importlib.util.spec_from_file_location("adm", ADM / "evaluator.py")
    adm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adm)
    adm.INCEPTION_V3_PATH = str(ADM / "classify_image_graph_def.pb")
    with np.load(REFERENCE) as ref:
        real = adm.FIDStatistics(ref["mu"], ref["sigma"])
    scores = {}
    tf = adm.tf
    with tf.Session(graph=tf.Graph(), config=tf.ConfigProto(intra_op_parallelism_threads=6)) as session:
        evaluator = adm.Evaluator(session)
        for name in ("euler", "ab2_s3", "per_step"):
            images = np.load(run / (name + ".npy"), mmap_mode="r")
            if images.shape != (n, 256, 256, 3) or images.dtype != np.uint8:
                raise ValueError("Expected uint8 NHWC RGB samples")
            features = np.empty((n, 2048), dtype=np.float64)
            for i in range(0, n, 16):
                batch = images[i:i+16].astype(np.float32)
                pool = session.run(evaluator.pool_features, {evaluator.image_input: batch})
                features[i:i+len(batch)] = pool.reshape(len(batch), 2048)
            score = evaluator.compute_statistics(features).frechet_distance(real)
            scores[name] = float(score)
            print(name, score, flush=True)
    metric = "fid_imagenet256_50k" if n == 50000 else "fid_imagenet256_pilot"
    result = dict(n=n, seed=meta["seed"], k=meta["k"], cfg=meta["cfg"],
                  sha256={p.name: h for p, h in HASHES.items()}, **{metric: scores})
    payload = json.dumps(result, allow_nan=False, indent=2)
    with (run / "fid.json").open("x", encoding="utf-8") as f:
        f.write(payload)


if __name__ == "__main__":
    main()
