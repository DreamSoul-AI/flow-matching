"""Compare single-ring crossings on the v4 and refined ODE paths."""
import sys
from pathlib import Path

import numpy as np

from ring_history import BASE, K, N, crossing, dump, velocity
from ring_joint import radii


def check(folder):
    data = np.load(folder/"paths.npz")
    # First 32 from each of eight test seeds, matched across solvers.
    idx = np.flatnonzero(np.arange(len(data["r"])) % N < 32)
    initial = data["r"][idx,0]
    rows = []
    for steps in (0,500,1000):
        if steps == 0:
            r,v = data["r"][idx],data["v"][idx]
        else:
            u = np.arange(steps+1)/steps
            mesh = 1.5*u-.5*u*u
            np.testing.assert_allclose(mesh[::steps//K],BASE,atol=1e-14)
            x = initial.copy()
            r,v = [x],[]
            for i,(a,b) in enumerate(zip(mesh[:-1],mesh[1:])):
                first = velocity(x,np.full_like(x,a),96)
                if i%(steps//K)==0:
                    v.append(first)
                x = x+(b-a)*velocity(x+.5*(b-a)*first,np.full_like(x,.5*(a+b)),96)
                if (i+1)%(steps//K)==0:
                    r.append(x)
            r = np.stack(r,1)
            v = np.stack(v,1)
        assert r.min()>0
        for name,(lo,hi) in crossing(r,v,offset=.0005 if not steps else 0.).items():
            rows.append(dict(nfe=2*steps or K,kind=name,missing=np.isinf(lo).mean(),
                             multiple=(hi-lo>1e-6).mean(),gap_10=(hi-lo>=.1).mean(),
                             endpoint_mae=abs(r[:,-1]-radii(-np.expm1(-initial**2/2))[1]).mean()))
            if steps==1000 and name=="state":
                j,i = np.unravel_index((hi-lo).argmax(),lo.shape)
                print("example",idx[j],i,initial[j],r[j,i],lo[j,i],hi[j,i])
    dump(folder/"refined.csv",rows)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
