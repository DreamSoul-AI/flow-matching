"""Independent low-NFE replay. Unconstrained threshold caches and learned restart head."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from low_nfe_ring import nn, load_field, TARGET
from scipy.stats import t as student
import numpy as np

from benchmark_low_nfe import (BUDGETS, CAL, RESTART, cached, dump, inputs, oracle,
                               prefix, resume, score, solver, torch)


def train_clock(net,b,cal):
    torch.manual_seed(118000+b)
    r = torch.cat([x[0] for x in cal])
    with torch.no_grad():
        z = prefix(net,r,b)
        idx = torch.tensor(np.concatenate([oracle(net,x,b)[1] for x,_,_ in cal]))
        features = torch.cat([r,z],1)
        mu,sd = features.mean(0),features.std(0)
        features = (features-mu)/sd
    clock = nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,len(RESTART)))
    opt = torch.optim.AdamW(clock.parameters(),lr=.004)
    for _ in range(900):
        k = torch.randint(len(r),(256,))
        loss = nn.functional.cross_entropy(clock(features[k]),idx[k])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return clock.eval(),mu,sd


def counted(net,fn):
    count = [0]
    def hook(module,args,output):
        count[0] += 1
    handle = net.body.register_forward_hook(hook)
    try:
        t = time.perf_counter()
        out = fn()
        ms = (time.perf_counter()-t)*1000
    finally:
        handle.remove()
    return out,count[0],ms


def main(weights,first,out):
    torch.set_num_threads(2)
    start = time.perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    meta = json.loads((first/"meta.json").read_text())
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==meta["sha256"]
    assert meta["target"]==TARGET
    net = load_field(weights)
    cal = [inputs(s) for s in CAL]
    rows,summary,choices,actions = [],[],[],[]
    for b in BUDGETS:
        cfg = meta["settings"][str(b)]
        clock,mu,sd = train_clock(net,b,cal)
        with (weights.parent/f"{out.name}-clock-{b}.pt").open("xb") as handle:
            torch.save(dict(weights=clock.state_dict(),mu=mu,sd=sd),handle)
        with torch.inference_mode():
            def cache(r,mode,c):
                return cached(net,r,b,mode,c,cfg["poly"],strict=False)[0]
            chosen = {}
            for mode in ("tea","easy"):
                opt = []
                for th in np.geomspace(.02,6,25):
                    calls = [counted(net,lambda:cache(r,mode,th))[1] for r,_,_ in cal]
                    choices.append(dict(nfe=b,method=mode,threshold=th,calls=np.mean(calls)))
                    opt.append((abs(np.mean(calls)-b),th))
                chosen[mode] = min(opt)[1]
            losses = []
            for c in RESTART:
                vals = [score(resume(net,prefix(net,r,b),torch.full_like(r,float(c)),b),d,y)[0]
                        for r,d,y in cal]
                losses.append(np.mean(vals))
            chosen["single"] = float(RESTART[np.argmin(losses)])
            def sample(r,key):
                if key in ("tea","easy"):
                    return cache(r,key,chosen[key])
                if key=="dense":
                    return solver(net,r,2*b,"euler")
                if key in ("learn","lookup","single"):
                    z = prefix(net,r,b)
                    if key=="learn":
                        idx = clock((torch.cat([r,z],1)-mu)/sd).argmax(1,keepdim=True)
                        t = torch.from_numpy(RESTART)[idx]
                    elif key=="lookup":
                        t = torch.tensor(np.array(cfg["times"])[np.searchsorted(cfg["edges"],r.numpy())],dtype=r.dtype)
                    else:
                        t = torch.full_like(z,chosen[key])
                    return resume(net,z,t,b)
                return solver(net,r,b,key,cfg["chosen"].get(key,1))
            methods = ("dense","euler","shift","ab2","midpoint","tea","easy","single","lookup","learn")
            predictions,lookups = [],[]
            for key in methods:
                sample(cal[0][0],key)
            for seed in range(115100,115116):
                r,d,y = inputs(seed)
                z = prefix(net,r,b)
                predictions.extend(RESTART[clock((torch.cat([r,z],1)-mu)/sd).argmax(1).numpy()])
                lookups.extend(np.array(cfg["times"])[np.searchsorted(cfg["edges"],r[:,0].numpy())])
                for key in np.random.default_rng(seed+b).permutation(methods):
                    pred,count,ms = counted(net,lambda:sample(r,key))
                    if key not in ("tea","easy"):
                        assert count==(2*b if key=="dense" else b)
                    u,v = score(pred,d,y)
                    rows.append(dict(nfe=b,seed=seed,method=key,actual=count,ms=ms,u=u,v=v,
                                     parameter=chosen.get(key,"")))
            for a,k in zip(*np.unique(predictions,return_counts=True)):
                actions.append(dict(budget=b,restart=a,count=k,
                                    lookup_agreement=np.mean(np.array(lookups)==predictions)))
            def series(k,col="u"):
                return np.array([a[col] for a in rows if a["nfe"]==b and a["method"]==k])
            for key in methods:
                rec = dict(nfe=b,method=key,actual=series(key,"actual").mean(),u=series(key).mean(),
                           v=series(key,"v").mean(),ms=np.median(series(key,"ms")),
                           speedup=np.median(series("dense","ms"))/np.median(series(key,"ms")))
                for other in ("ab2","midpoint","single","lookup","tea","easy"):
                    diff = series(key)-series(other)
                    h = student.ppf(.975,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff))
                    for name,value in zip(("diff","lo","hi","wins"),(diff.mean(),diff.mean()-h,diff.mean()+h,int((diff<0).sum()))):
                        rec[name+"_"+other] = value
                summary.append(rec)
            print(b,chosen,flush=True)
    dump(out/"summary.csv",summary)
    dump(out/"paired.csv",rows)
    dump(out/"thresholds.csv",choices)
    dump(out/"choices.csv",actions)
    (out/"meta.json").write_text(json.dumps(dict(target=TARGET,sha256=meta["sha256"],
        seconds=time.perf_counter()-start),indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","first","out"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    main(args.weights,args.first,args.out)
