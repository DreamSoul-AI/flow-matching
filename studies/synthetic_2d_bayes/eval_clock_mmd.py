"""Compare frozen clocks against independent target samples, with paired seeds."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import t as student

from train_clock_heads import heads, real, torch
from learn_decisions import FIELDS, flow, models
from test_trained_clocks import ARMS, run

N = 512
REPS = 12
SCALES = (.1, .3, 1., 3.)


def target(name, seed):
    torch.manual_seed(seed)
    if name == "two_rings":
        # The training sampler fixes counts. Use iid memberships for the U statistic.
        theta = torch.rand(N)*2*torch.pi
        r = 1.2+1.4*torch.randint(2, (N,))+.07*torch.randn(N)
        return torch.stack([r*theta.cos(), r*theta.sin()], 1).double().numpy()
    return real(name, N).double().numpy()


def kernel(x, y):
    d = cdist(x, y, "sqeuclidean")
    return sum(np.exp(-d/(2*s*s)) for s in SCALES)/len(SCALES)


def mmd(x, y, yy=None):
    n = len(x)
    assert n == len(y) and n > 1
    xx = kernel(x, x).mean()
    if yy is None:
        yy = kernel(y, y).mean()
    xy = kernel(x, y).mean()
    return (1000*((n*(xx+yy)-2)/(n-1)-2*xy), 1000*(xx+yy-2*xy))


def dump(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def evaluate(args, name, idx):
    meta = json.loads((args.records/(name+".json")).read_text())
    clocks, nets = heads(), models()
    for net, folder, key in [(clocks,args.clocks,name),(nets,args.decisions,name+"_decision")]:
        file = folder/(key+".pt")
        if hashlib.sha256(file.read_bytes()).hexdigest() != meta[key]["sha256"]:
            raise ValueError(file)
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
    seeds = list(range(73000+100*idx,73000+100*idx+REPS))
    z = np.vstack([np.random.default_rng(s).standard_normal((N,2)) for s in seeds])
    y = [target(name, s+10000) for s in seeds]
    yy = [kernel(a,a).mean() for a in y]
    rows, summary, scores = [], [], {}
    for key in (*ARMS, "real_real"):
        if key == "real_real":
            samples = [target(name,s+20000) for s in seeds]
        else:
            samples = np.split(run(flow(name),z,key,clocks,nets,meta["static"]),REPS)
        scores[key] = np.array([mmd(x,a,b) for x,a,b in zip(samples,y,yy)])
        if not np.isfinite(scores[key]).all():
            raise ValueError(key)
        for seed,(u,v) in zip(seeds,scores[key]):
            rows.append(dict(field=name,seed=seed,method=key,n=N,nfe=0 if key=="real_real" else 250,u=u,v=v))
    for key, arr in scores.items():
        row = dict(field=name,method=key,u=arr[:,0].mean(),v=arr[:,1].mean())
        for other in ("fixed","static_menu","start_only"):
            d = (arr-scores[other])[:,0]
            half = student.ppf(.975,REPS-1)*d.std(ddof=1)/np.sqrt(REPS)
            for stat,value in zip(("delta","lo","hi","wins"),(d.mean(),d.mean()-half,d.mean()+half,int((d<0).sum()))):
                row[stat+"_"+other] = value
        summary.append(row)
    dump(args.output/(name+".csv"),rows)
    print(name,summary[6],flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("clocks","decisions","records","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    start = time.perf_counter()
    dump(args.output/"summary.csv",[row for i,name in enumerate(FIELDS) for row in evaluate(args,name,i)])
    print(time.perf_counter()-start)
