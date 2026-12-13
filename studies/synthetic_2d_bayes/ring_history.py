"""Time identifiability on frozen Ring paths. Reordering is observation replay only."""
import argparse
import json
import time
from pathlib import Path

from eval_clock_mmd import dump
from learn_decisions import BASE, K, torch, nn
from ring_joint import velocity
import numpy as np

N = 128
TRAIN = range(55100,55116)
TEST = range(56100,56108)
MODES = ("forward","jump","back","local","random")
DIMS = {"anchor":2,"prev_time":3,"direction":4,"history":6}
STEPS = 2400


def paths(seeds):
    r0 = np.concatenate([np.linalg.norm(np.random.default_rng(s).normal(size=(N,2)),axis=1)
                         for s in seeds])
    r = r0.copy()
    rs,vs = [r0], []
    for t,end in zip(BASE[:-1],BASE[1:]):
        v = velocity(r,np.full_like(r,t+.0005),96)
        vs.append(v)
        r = r+(end-t)*v
        rs.append(r)
    assert len(vs)==250 and np.min(rs)>0
    return np.stack(rs,1), np.stack(vs,1)


def crossing(r,v,offset=.0005):
    # First and last times attaining each radius on the linearly joined path.
    z = r[:,:-1]+(1-BASE[:-1]-offset)*v
    counts = {}
    for name,obs in (("state",r[:,:-1]),("extrapolated",z)):
        lo = np.full_like(obs,np.inf)
        hi = -lo
        for i,(a,b) in enumerate(zip(BASE[:-1],BASE[1:])):
            start,stop = r[:,i:i+1],r[:,i+1:i+2]
            assert np.all(start!=stop)
            ok = (obs>=np.minimum(start,stop)) & (obs<=np.maximum(start,stop))
            t = a+(b-a)*(obs-start)/(stop-start)
            lo = np.where(ok,np.minimum(lo,t),lo)
            hi = np.where(ok,np.maximum(hi,t),hi)
        counts[name] = (lo,hi)
        if name=="state":
            assert np.all((lo<=BASE[:-1]+1e-10)&(hi>=BASE[:-1]-1e-10))
    return counts


def pairs(rng,shape,mode=None):
    # Hidden current index uniform, previous observation chosen conditional on it.
    i = rng.integers(K,size=shape)
    m = rng.integers(len(MODES),size=shape) if mode is None else MODES.index(mode)
    before = rng.integers(1,5,size=shape)
    large = rng.integers(50,151,size=shape)
    rand = rng.integers(K,size=shape)
    local = rng.choice([-1,1],size=shape)*rng.integers(1,13,size=shape)
    j = np.choose(m,[i-before,i-large,i+large,i+local,rand])
    return i,j


def features(r,v,k,i,j):
    a,b = r[k,i],r[k,j]
    return np.stack((r[k,0],a,BASE[j],np.sign(a-b),b,v[k,j]),axis=-1).astype("float32")


def fit(r,v,seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    nets = nn.ModuleDict({name:nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Linear(64,64),
                                            nn.SiLU(),nn.Linear(64,101)) for name,dim in DIMS.items()})
    opt = torch.optim.AdamW(nets.parameters(),lr=.003,weight_decay=.0001)
    for _ in range(STEPS):
        i,j = pairs(rng,1024)
        valid = (j>=0)&(j<K)
        i,j = i[valid][:512],j[valid][:512]
        assert len(i)==512
        k = rng.integers(len(r),size=len(i))
        x = torch.from_numpy(features(r,v,k,i,j))
        y = torch.from_numpy(np.rint(100*BASE[i]).astype(np.int64))
        loss = sum(nn.functional.cross_entropy(nets[key](x[:,:d]),y) for key,d in DIMS.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return nets.eval()


@torch.inference_mode()
def evaluate(nets,r,v,seed):
    rng = np.random.default_rng(57100)
    rows = []
    for mode in MODES:
        i,j = pairs(rng,(len(r),256),mode)
        valid = (j>=0)&(j<K)
        k = np.broadcast_to(np.arange(len(r))[:,None],i.shape)[valid]
        i,j = i[valid],j[valid]
        x = torch.from_numpy(features(r,v,k,i,j))
        results = {}
        for key,d in DIMS.items():
            pred = torch.cat([nets[key](a[:,:d]).softmax(1) @ torch.linspace(0,1,101)
                              for a in x.split(4096)]).numpy()
            results[key] = abs(pred-BASE[i])
        for b,test in enumerate([*TEST,"all"]):
            select = k//N==b if test!="all" else np.ones_like(k,dtype=bool)
            rows.append(dict(fit=seed,test=test,order=mode,n=int(select.sum()),
                             copy_previous=abs(BASE[j]-BASE[i])[select].mean(),
                             **{key:e[select].mean() for key,e in results.items()}))
    return rows


def main(out):
    torch.set_num_threads(2)
    start = time.perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    train = paths(TRAIN)
    r,v = paths(TEST)
    counts = crossing(r,v)
    info = []
    for name,(lo,hi) in counts.items():
        for b,s in enumerate([*TEST,"all"]):
            sl = slice(b*N,(b+1)*N) if s!="all" else slice(None)
            gap = hi[sl]-lo[sl]
            info.append(dict(kind=name,seed=s,n=gap.size,missing=np.isinf(lo[sl]).mean(),
                             multiple=(gap>1e-6).mean(),gap_10=(gap>=.1).mean(),
                             gap_25=(gap>=.25).mean(),paths_10=(gap>=.1).any(1).mean()))
        print(info[-1],flush=True)
    dump(out/"crossings.csv",info)
    np.savez_compressed(out/"paths.npz",r=r,v=v,t=BASE)
    rows = []
    for seed in (58100,58101,58102):
        nets = fit(*train,seed)
        torch.save(nets.state_dict(),out/f"nets-{seed}.pt")
        rows.extend(evaluate(nets,r,v,seed))
        dump(out/f"fit-{seed}.csv",rows[-len(MODES)*(len(TEST)+1):])
        print(seed,time.perf_counter()-start,rows[-1],flush=True)
    summary = []
    for mode in MODES:
        sub = [d for d in rows if d["test"]=="all" and d["order"]==mode]
        summary.append(dict(order=mode,n=sub[0]["n"],**{key:np.mean([d[key] for d in sub])
                            for key in ("copy_previous",*DIMS)}))
    dump(out/"summary.csv",summary)
    (out/"info.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,
        torch=str(torch.__version__),numpy=np.__version__,device="cpu"),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
