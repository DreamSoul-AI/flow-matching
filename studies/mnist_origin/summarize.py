"""Summarize paired scores. Select the next query on calibration batches only."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t


def summarize(out):
    with (out/"scores.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==3*16*53
    def select(mode,b,k=0,s=0.):
        r=sorted((a for a in rows if a["method"]==mode and int(a["nfe"])==b
                  and int(a["remaining"])==k and float(a["next_t"])==s),
                 key=lambda a:(a["model"],a["seed"]))
        assert len(set((a["model"],a["seed"]) for a in r))==len(r)==48
        return np.array([[float(a[f]) for f in ("mmd_v","diversity","outside")] for a in r]).reshape(3,16,3)
    result=[]
    def add(mode,b,k,s,x,control,policy="uniform"):
        test=x[:,4:]
        diff=(test[:,:,0]-control[:,4:,0]).mean(0)
        half=t.ppf(.975,11)*diff.std(ddof=1)/np.sqrt(12)
        result.append(dict(policy=policy,method=mode,nfe=b,remaining=k,s=s,mmd=test[:,:,0].mean(),
                           diversity=test[:,:,1].mean(),outside=test[:,:,2].mean(),
                           diff=diff.mean(),lo=diff.mean()-half,hi=diff.mean()+half,
                           wins=int((test[:,:,0].mean(1)<control[:,4:,0].mean(1)).sum())))
    ref=select("real",0)
    add("real",0,0,0,ref,ref)
    for b in (2,4,8,16):
        for mode in ("fixed","euler","fresh","ab2"):
            add(mode,b,0,0,select(mode,b),select("euler",b))
    for mode in ("fixed","euler"):
        for k in (1,3):
            grids={i/10:select(mode,k+2,k,i/10) for i in range(1,10)}
            def loss(s):
                return grids[s][:,:4,0].mean()
            best=min(grids,key=loss)
            forward=min([s for s in grids if s>=.5],key=loss)
            for policy,s in (("free",best),("nondecreasing",forward)):
                add(mode,k+2,k,s,grids[s],grids[forward],policy)
    with (out/"summary.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,result[0].keys(),lineterminator="\n")
        w.writeheader()
        for row in result:
            w.writerow({k:(v if isinstance(v,str) else round(v,6)) for k,v in row.items()})


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
