"""One forward jump: enumerate restart times at fixed extrapolated positions."""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from ring_joint import radii
from ring_skip import K, BASE, SIZE, step, dump, target, mmd, torch, posterior, load_head

START = (0,25,50,75,100,125,150,175,200)
SEEDS = range(89100,89112)
MIN_SKIP = 25


def continuation(n):
    # Dynamic programming on radius, used only to rank candidates.
    mesh = np.linspace(0,np.sqrt(5),n)**2
    table = np.empty((K+1,n))
    table[K] = mesh
    for j in reversed(range(K)):
        t = BASE[j]
        nxt = mesh+(BASE[j+1]-t)*step(mesh,np.full_like(mesh,t))
        # Out-of-domain outer cells must not affect any tested candidate.
        assert nxt.min()>-1e-12
        table[j] = np.interp(nxt,mesh,table[j+1],right=np.nan)
    return mesh,table


def replay(z,choice):
    x = z.copy()
    for j in range(int(choice.min()),K):
        active = choice<=j
        t = BASE[j]
        x[active] += (BASE[j+1]-t)*step(x[active],np.full(active.sum(),t))
    assert np.isfinite(x).all() and x.min()>0
    return x


def main(root,out):
    torch.set_num_threads(2)
    begin = time.perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    net = load_head(root)
    noise = np.vstack([np.random.default_rng(seed).standard_normal((SIZE,2)) for seed in SEEDS])
    initial = np.linalg.norm(noise,axis=1)
    direction = noise/initial[:,None]
    goal = radii(-np.expm1(-initial**2/2))[1]
    refs = [target("ring",seed+10000) for seed in SEEDS]
    r = initial.copy()
    traj,anchors = [],{}
    for i,t in enumerate(BASE[:-1]):
        traj.append(r)
        v = step(r,np.full_like(r,t))
        if i in START:
            anchors[i] = r+(1-t-.0005)*v
        r = r+(BASE[i+1]-t)*v
    traj = np.column_stack(traj)
    base = r
    baseline = abs(base-goal)
    mesh,table = continuation(4097)
    fine,refined = continuation(8193)
    rows,summary,scan = [],[],[]
    for i,z in anchors.items():
        assert 0<z.min() and z.max()<5
        # At least 25 omitted evaluations, leave at least one actual call.
        times = np.arange(i+1+MIN_SKIP,K)
        pred = np.array([np.interp(z,fine,refined[j]) for j in times])
        alt = np.array([np.interp(z,mesh,table[j]) for j in times])
        assert np.isfinite(pred).all() and np.isfinite(alt).all()
        losses = abs(pred-goal)
        idx = np.arange(len(z))
        best = times[losses.argmin(0)]
        geom = times[abs(traj[:,times]-z[:,None]).argmin(1)]
        p = posterior(net,initial,z)
        mode = times[p[:,np.rint(BASE[times]*100).astype(int)].argmax(1)]
        # Oracle and matching cannot consult the evaluation target point cloud.
        for j,e in zip(times,losses):
            scan.append(dict(source=i,restart=j,t=BASE[j],nfe=K-j+i+1,
                             approx_mae=e.mean(),frac_better=(e<baseline).mean()))
        for method,choice in [("base",None),("oracle",best),("nearest",geom),("peak",mode)]:
            if choice is None:
                final = base
                calls = np.full(len(z),K)
                err = np.zeros(len(z))
            else:
                final = replay(z,choice)
                calls = K-choice+i+1
                assert calls.max()<=K-MIN_SKIP
                err = abs(pred[choice-times[0],idx]-final)
            vals = []
            for b,seed in enumerate(SEEDS):
                s = slice(b*SIZE,(b+1)*SIZE)
                u,v = mmd(direction[s]*final[s,None],refs[b])
                d = abs(final[s]-goal[s])
                vals.append(dict(source=i,method=method,seed=seed,nfe=calls[s].mean(),u=u,v=v,
                                 mae=d.mean(),better=(d<baseline[s]).mean(),within_001=(d<=.01).mean(),
                                 replay_error=err[s].mean()))
            rows.extend(vals)
            if choice is None:
                original = np.array([a["u"] for a in vals])
            delta = np.array([a["u"] for a in vals])-original
            half = student.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
            summary.append(dict(source=i,t=BASE[i],method=method,**{
                k:np.mean([a[k] for a in vals]) for k in list(vals[0])[3:]},
                delta=delta.mean(),lo=delta.mean()-half,hi=delta.mean()+half,
                max_replay_error=err.max(),rank_stability=(best==times[abs(alt-goal).argmin(0)]).mean()))
        print(i,summary[-3]["mae"],summary[-3]["delta"],flush=True)
    dump(out/"scan.csv",scan)
    dump(out/"paired.csv",rows)
    dump(out/"summary.csv",summary)
    print("seconds",time.perf_counter()-begin)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    main(args.root,args.out)
