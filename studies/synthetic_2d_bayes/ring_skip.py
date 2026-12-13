"""Frozen Ring inference and one forward skip per path, with paired counterfactuals."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from eval_clock_mmd import dump, mmd, target, N as SIZE
from ring_history import torch, nn, BASE, K, crossing, velocity
import numpy as np
from scipy.stats import t as student


def load_head(root):
    net = nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,101))
    weights = torch.load(root/"nets-58100.pt",map_location="cpu",weights_only=True)
    net.load_state_dict({k[7:]:v for k,v in weights.items() if k.startswith("anchor.")})
    return net.eval()


@torch.inference_mode()
def posterior(net,r0,r):
    inp = torch.tensor(np.column_stack((r0,r)),dtype=torch.float32)
    return np.concatenate([net(x).softmax(1).numpy() for x in inp.split(4096)])


def threshold(score,missing):
    grid = np.linspace(0,1,501)
    def cdf(mask):
        return np.searchsorted(np.sort(score[mask]),grid)/mask.sum()
    return grid[np.argmax(cdf(missing)-cdf(~missing))]


def coverage(root,net,out):
    data = np.load(root/"paths.npz")
    r,v = data["r"],data["v"]
    z = r[:,:-1]+(1-BASE[:-1]-.0005)*v
    split = 4*128*K
    rows = []
    for name,(lo,hi) in crossing(r,v).items():
        obs = r[:,:-1] if name=="state" else z
        p = posterior(net,np.repeat(r[:,0],K),obs.ravel())
        lo,hi = lo.ravel(),hi.ravel()
        if name=="extrapolated":
            score = p.max(1)
            cut = threshold(score[:split],np.isinf(lo[:split]))
            missing = np.isinf(lo[split:])
            reject = score[split:] < cut
            dump(out/"confusion.csv",[dict(threshold=cut,missing=int(missing.sum()),
                n=len(missing),tp=int((missing&reject).sum()),fp=int((~missing&reject).sum()),
                fn=int((missing&~reject).sum()),tn=int((~missing&~reject).sum()))])
        p,lo,hi = p[split:],lo[split:],hi[split:]
        # Integrate piecewise-linear interpolant of class scores at 100 cell centers.
        mass = (p[:,1:]+p[:,:-1])*.5
        mu = p @ np.linspace(0,1,101)
        idx = np.arange(len(p))
        a,b = [np.floor(np.clip(h,0,1)*100).astype(int).clip(0,99) for h in (lo,hi)]
        for width in (10,20):
            start = np.rint(mu*100-width/2).astype(int).clip(0,100-width)
            order = np.argsort(-mass,axis=1,kind="stable")
            for method in ("mean","top"):
                chosen = np.zeros_like(mass,dtype=bool)
                cells = start[:,None]+np.arange(width) if method=="mean" else order[:,:width]
                chosen[idx[:,None],cells]=True
                assert np.all(chosen.sum(1)==width)
                first,last = chosen[idx,a],chosen[idx,b]
                segments = chosen[:,0]+np.sum(chosen[:,1:]&~chosen[:,:-1],axis=1)
                for group,mask in (("single",hi-lo<=1e-6),("multiple",hi-lo>1e-6)):
                    for j in [0,1,2,3,None]:
                        valid = np.isfinite(lo)&mask
                        if j is not None:
                            valid &= idx//(128*K)==j
                        rows.append(dict(kind=name,width=width/100,method=method,group=group,
                            seed="all" if j is None else 56104+j,n=int(valid.sum()),
                            any_hit=(first|last)[valid].mean(),both_extremes=(first&last)[valid].mean(),
                            segments=segments[valid].mean()))
    dump(out/"coverage.csv",rows)
    return float(cut)


def step(r,t):
    return velocity(r,t+.0005,96)


def fixed(start,n):
    u = np.arange(n+1)/n
    ts = 1.5*u-.5*u*u
    x = start.copy()
    for t,end in zip(ts,ts[1:]):
        x += (end-t)*step(x,np.full_like(x,t))
    return x


def skip(start,net,cut):
    x = start.copy()
    control = start.copy()
    i = np.zeros(len(x),dtype=int)
    jump = np.zeros_like(i)
    nfe = np.zeros_like(i)
    calls = np.zeros_like(i)
    while np.any(i<K):
        k = np.flatnonzero(i<K)
        t = BASE[i[k]]
        v = step(x[k],t)
        vc = v.copy()
        prior = jump[k]>0
        if prior.any():
            vc[prior] = step(control[k[prior]],t[prior])
        nfe[k] += 1
        z = x[k]+(1-t-.0005)*v
        nxt = i[k]+1
        probe = np.flatnonzero((~prior)&(t<.87))
        if len(probe):
            p = posterior(net,start[k[probe]],z[probe])
            calls[k[probe]] += 1
            mode = p.argmax(1)/100
            accept = (p.max(1)>=cut)&(mode>=t[probe]+.08)&(mode<=.95)&(z[probe]>0)
            hit = probe[accept]
            nxt[hit] = np.searchsorted(BASE,mode[accept])
            jump[k[hit]] = nxt[hit]-i[k[hit]]-1
        else:
            hit = np.array([],dtype=int)
        assert np.all(nxt>i[k]) and np.all(nxt<=K)
        dt = BASE[nxt]-t
        x[k] += dt*v
        control[k] += dt*vc
        x[k[hit]] = z[hit]
        i[k] = nxt
    assert np.all(nfe+jump==K) and min(x.min(),control.min())>0
    np.testing.assert_array_equal(x[jump==0],control[jump==0])
    return x,control,nfe,calls


def main(root,out):
    start_time = time.perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    net = load_head(root)
    cut = coverage(root,net,out)
    print("cut",cut,flush=True)
    rows = []
    for seed in range(88100,88112):
        noise = np.random.default_rng(seed).standard_normal((SIZE,2))
        r = np.linalg.norm(noise,axis=1)
        ref = target("ring",seed+10000)
        post,control,nfe,calls = skip(r,net,cut)
        avg = int(np.rint(nfe.mean()))
        for method,x,n in [("v4",fixed(r,K),K),("coarse",fixed(r,avg),avg),
                           ("fixed32",fixed(r,32),32),("same_jump_euler",control,nfe.mean()),
                           ("posterior",post,nfe.mean())]:
            pts = noise*(x/r)[:,None]
            u,v = mmd(pts,ref)
            rows.append(dict(seed=seed,method=method,nfe=n,u=u,v=v,radius_mean=x.mean(),
                             radius_sd=x.std(),jump_rate=(nfe<K).mean() if method in ("posterior","same_jump_euler") else 0,
                             head_calls=calls.mean() if method in ("posterior","same_jump_euler") else 0))
        print(seed,avg,flush=True)
    dump(out/"paired.csv",rows)
    summary = []
    for key in dict.fromkeys(a["method"] for a in rows):
        sub = [a for a in rows if a["method"]==key]
        vals = {col:np.mean([a[col] for a in sub]) for col in list(sub[0])[2:]}
        for base in ("v4","same_jump_euler","coarse"):
            delta = np.array([a["u"] for a in sub])-np.array([a["u"] for a in rows if a["method"]==base])
            h = student.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
            for stat,value in zip(("diff","lo","hi","wins"),(delta.mean(),delta.mean()-h,delta.mean()+h,int((delta<0).sum()))):
                vals[stat+"_"+base] = value
        summary.append(dict(method=key,**vals))
    dump(out/"summary.csv",summary)
    hashes = {p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in ("nets-58100.pt","paths.npz")}
    (out/"meta.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start_time,sha256=hashes),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    main(args.root,args.out)
