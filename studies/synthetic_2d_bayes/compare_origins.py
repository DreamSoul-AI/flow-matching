"""Cross-replay optimized times and test uniform grids on fresh Ring samples."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from gradient_query_oracle import dump, inputs, score, solver, load_field, rollout, fixed_origin, torch


def evaluate(model, r, d, y, q, method):
    hits = []
    hook = model.body.register_forward_hook(lambda m, args, out: hits.append(len(out)))
    try:
        if method == "ab2":
            x = solver(model,r,len(q),"ab2")
        else:
            x = (fixed_origin if method == "fixed" else rollout)(model,r,q)
    finally:
        hook.remove()
    assert hits == [len(r)] * len(q)
    u,v = score(x,d,y)
    return dict(u=u, v=v, outside=int(((x.abs()-2).abs()>.4).sum()), max_r=float(x.abs().max()))


def cross(root, out):
    path = root/"x1-low-v1/field.pt"
    model = load_field(path)
    rows = []
    for origin,version in (("fixed","v3"),("euler","v2")):
        for suffix in ("","-bounded"):
            folder = root/f"gradient-{origin}{suffix}-{version}"
            meta = json.loads((folder/"meta.json").read_text())
            assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            paths = np.load(folder/"queries.npz")
            with (folder/"paired.csv").open() as f:
                for row in csv.DictReader(f):
                    b, seed, arm = int(row["budget"]), int(row["seed"]), row["method"]
                    if arm == "sorted_free" or (suffix and arm != "free"):
                        continue
                    q = torch.tensor(paths[f"{seed}_{b}_{arm}"])[:,:,None]
                    assert len(q)==b and (q[0]==0).all() and q.min()>=0 and q.max()<1
                    r,d,y = inputs(seed)
                    label = "bounded" if suffix else ("uniform" if arm=="euler" else arm)
                    for method in ("fixed","euler"):
                        stats = evaluate(model,r,d,y,q,method)
                        if method == origin:
                            np.testing.assert_allclose(stats["v"],float(row["test_v"]),atol=1e-6)
                        rows.append(dict(b=b,seed=seed,source=origin,grid=label,method=method,
                                         reverse=float(row["reverse"]),**stats))
    dump(out/"cross.csv",rows)


def fresh(root,out):
    rows = []
    for i in (1,2,3):
        model = load_field(root/f"x1-low-v{i}/field.pt")
        for seed in range(137100,137112):
            r,d,y = inputs(seed)
            for b in (2,4,8,16):
                q = torch.arange(b,dtype=r.dtype)[:,None,None].expand(-1,len(r),1)/b
                for method in ("fixed","euler","ab2"):
                    stats = evaluate(model,r,d,y,q,method)
                    rows.append(dict(model=i,b=b,seed=seed,method=method,**stats))
                if b==2:
                    torch.testing.assert_close(fixed_origin(model,r,q),rollout(model,r,q))
                torch.testing.assert_close(rollout(model,r,q),solver(model,r,b,"euler"),atol=2e-5,rtol=1e-5)
    dump(out/"fresh.csv",rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    root, out = map(Path,sys.argv[1:])
    out.mkdir(exist_ok=False,parents=True)
    cross(root,out)
    fresh(root,out)
