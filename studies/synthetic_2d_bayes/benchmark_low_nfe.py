"""Low-budget Ring: solvers, bounded caching, one-shot time reassignment."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.stats import t as student

from low_nfe_ring import TARGET, cached, coefficients, load_field, torch
from eval_clock_mmd import N, target, mmd, dump
from ring_joint import radii

CAL = range(113100,113104)
TEST = range(114100,114112)
BUDGETS = (4,8,16,32)
RESTART = np.linspace(.51,.99,17,dtype=np.float32)


def inputs(seed):
    noise = np.random.default_rng(seed).standard_normal((N,2))
    r = np.linalg.norm(noise,axis=1)
    return torch.tensor(r[:,None],dtype=torch.float32),noise/r[:,None],target("ring",seed+10000)


def query(net,x,t):
    if not 0 <= t < 1:
        raise ValueError(t)
    return (net(x,torch.full_like(x,float(t)))-x)/(1-t)


def solver(net,r,b,mode,shift=1):
    x = r
    n = b//2 if mode=="midpoint" else b
    u = np.arange(n+1)/n
    ts = u*shift/(1+(shift-1)*u)
    for i,t in enumerate(ts[:-1]):
        h = ts[i+1]-t
        v = query(net,x,t)
        if mode=="midpoint":
            v = query(net,x+h*.5*v,t+h*.5)
        if mode=="ab2" and i:
            x = x+h*(v+.5*(v-last))
        else:
            x = x+h*v
        last = v
    return x


def prefix(net,r,b):
    x = r
    n = b//2
    for i in range(n):
        t = i/b
        if i==n-1:
            return net(x,torch.full_like(x,t))
        x = x+query(net,x,t)/b


def resume(net,z,t,b):
    x = z
    h = (1-t)/(b//2)
    for i in range(b//2):
        end = net(x,t+h*i)
        x = end if i==b//2-1 else x+(end-x)/(b//2-i)
    return x


def oracle(net,r,b):
    z = prefix(net,r,b)
    candidates = torch.tensor(RESTART).repeat(len(r),1).reshape(-1,1)
    pred = resume(net,z.repeat_interleave(len(RESTART),0),candidates,b).reshape(len(r),-1)
    y = radii(-np.expm1(-r.numpy().astype(float)**2/2))[1]
    idx = abs(pred.numpy()-y).argmin(1)
    return pred[torch.arange(len(r)),idx,None],idx


def score(x,direction,ref):
    assert x.shape==(N,1) and torch.isfinite(x).all()
    return mmd(x.numpy()*direction,ref)


def configure(net,cal,b):
    a,y = np.array(sum([coefficients(net,r,b) for r,_,_ in cal],[])).T
    poly = np.polyfit(a,y,4)
    chosen = {}
    trials = []
    for mode,options in [("shift",[.5,1.,1.5,2.,3.,4.]),
                         ("tea",[.02,.05,.1,.2,.4,.8,1.6,3.2]),
                         ("easy",[.02,.05,.1,.2,.4,.8,1.6,3.2])]:
        results = []
        for opt in options:
            values = []
            for r,d,ref in cal:
                x = solver(net,r,b,mode,opt) if mode=="shift" else cached(net,r,b,mode,opt,poly)[0]
                values.append(score(x,d,ref)[0])
            results.append(np.mean(values))
            trials.append(dict(nfe=b,method=mode,parameter=opt,u=results[-1]))
        chosen[mode] = options[np.argmin(results)]
    # Amortize offline oracle with piecewise constant bins of initial radius.
    rs,ids = [],[]
    for r,_,_ in cal:
        _,idx = oracle(net,r,b)
        rs.extend(r[:,0].tolist())
        ids.extend(idx)
    chunks = np.array_split(np.argsort(rs),64)
    edges = np.array([np.max(np.array(rs)[c]) for c in chunks[:-1]])
    times = np.array([RESTART[int(np.median(np.array(ids)[c]))] for c in chunks])
    return chosen,poly,edges,times,trials


@torch.inference_mode()
def main(path,out):
    start = time.perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    net = load_field(path)
    cal = [inputs(s) for s in CAL]
    rows,summary,trials = [],[],[]
    settings = {}
    for b in BUDGETS:
        chosen,poly,edges,times,grid = configure(net,cal,b)
        trials.extend(grid)
        settings[b] = dict(chosen=chosen,poly=poly.tolist(),edges=edges.tolist(),times=times.tolist())
        for s in TEST:
            r,d,ref = inputs(s)
            methods = ["euler","shift","midpoint","ab2","easy","tea","lookup","oracle"]
            for key in np.random.default_rng(s+b).permutation(methods):
                used = [0]
                def count(module,args,output):
                    used[0] += len(args[0])
                hook = net.body.register_forward_hook(count)
                begin = time.perf_counter()
                forced = 0
                if key=="oracle":
                    x,idx = oracle(net,r,b)
                elif key=="lookup":
                    z = prefix(net,r,b)
                    t = torch.from_numpy(times[np.searchsorted(edges,r.numpy())])
                    x = resume(net,z,t,b)
                elif key in ("tea","easy"):
                    x,forced = cached(net,r,b,key,chosen[key],poly)
                else:
                    x = solver(net,r,b,key,chosen.get(key,1))
                ms = 1000*(time.perf_counter()-begin)
                hook.remove()
                actual = used[0]/N
                assert actual==(b if key!="oracle" else (1+len(RESTART))*b//2)
                if key=="oracle":
                    check = resume(net,prefix(net,r,b),torch.tensor(RESTART[idx,None]),b)
                    torch.testing.assert_close(check,x,atol=1e-5,rtol=1e-5)
                u,v = score(x,d,ref)
                rows.append(dict(nfe=b,method=key,seed=s,actual=actual,u=u,v=v,ms=ms,forced=forced,
                                 radius_mean=x.abs().mean().item(),radius_sd=x.abs().std().item()))
        for key in methods:
            def series(method,col):
                return np.array([a[col] for a in rows if a["method"]==method and a["nfe"]==b])
            rec = dict(nfe=b,method=key,ms=np.median(series(key,"ms")))
            for col in ("actual","u","v","forced","radius_mean","radius_sd"):
                rec[col] = series(key,col).mean()
            for other in ("euler","shift","midpoint","ab2","tea","easy"):
                diff = series(key,"u")-series(other,"u")
                half = student.ppf(.975,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff))
                for tag,num in zip(("diff","lo","hi","wins"),(diff.mean(),diff.mean()-half,diff.mean()+half,int((diff<0).sum()))):
                    rec[tag+"_"+other] = num
            summary.append(rec)
        print(b,chosen,[(a["method"],round(a["v"],4)) for a in summary if a["nfe"]==b],flush=True)
    dump(out/"summary.csv",summary)
    dump(out/"paired.csv",rows)
    dump(out/"calibration.csv",trials)
    (out/"meta.json").write_text(json.dumps(dict(target=TARGET,seconds=time.perf_counter()-start,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),settings=settings),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    main(args.weights,args.out)
