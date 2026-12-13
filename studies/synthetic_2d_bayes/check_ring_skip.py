"""Post hoc matched budget and exact candidate sweeps at source 125."""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t as student

from ring_skip import BASE, K, SIZE, dump, fixed, mmd, target, torch
from ring_skip_oracle import MIN_SKIP, SEEDS, step, radii


def check(folder):
    torch.set_num_threads(2)
    with (folder/"paired.csv").open() as f:
        records = {(int(a["seed"]),a["method"]):a for a in csv.DictReader(f) if a["source"]=="125"}
    rows, sweeps = [],[]
    i = 125
    selection = np.arange(i+1+MIN_SKIP,K)
    for seed in SEEDS:
        noise = np.random.default_rng(seed).standard_normal((SIZE,2))
        r0 = np.linalg.norm(noise,axis=1)
        ref = target("ring",seed+10000)
        u,v = mmd(noise*(fixed(r0,153)/r0)[:,None],ref)
        rows.append(dict(seed=seed,u=u,v=v,**{k:float(records[seed,k]["u"])-u
                     for k in ("base","oracle","nearest","peak")}))
        # Exact sweep on the first 16 starts of each seed.
        r = r0[:16].copy()
        goal = radii(-np.expm1(-r*r/2))[1]
        for j in range(i):
            r += (BASE[j+1]-BASE[j])*step(r,np.full_like(r,BASE[j]))
        z = r+(1-BASE[i]-.0005)*step(r,np.full_like(r,BASE[i]))
        x = np.repeat(z[:,None],len(selection),axis=1)
        for j in selection:
            mask = selection<=j
            y = x[:,mask].ravel()
            x[:,mask] += (BASE[j+1]-BASE[j])*step(y,np.full_like(y,BASE[j])).reshape(len(r),-1)
        for k in range(len(z)):
            best = np.argmin(abs(x[k]-goal[k]))
            for a,j in enumerate(selection):
                sweeps.append(dict(seed=seed,sample=k,r0=r0[k],r125=r[k],z=z[k],goal=goal[k],
                    restart=j,t=BASE[j],query=BASE[j]+.0005,nfe=K-j+i+1,
                    final=x[k,a],error=abs(x[k,a]-goal[k]),best=int(a==best)))
    dump(folder/"matched153.csv",rows)
    dump(folder/"exact.csv",sweeps)
    for key in ("v","base","oracle","nearest","peak"):
        x = np.array([r[key] for r in rows])
        print(key,x.mean(),student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    print([r for r in sweeps[:len(selection)] if r["best"] or r["restart"] in (151,200,249)])


if __name__=="__main__":
    check(Path(sys.argv[1]))
