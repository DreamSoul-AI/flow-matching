"""Compare budget-specific calibration with a shared time, equally weighting k=1 and k=3."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t


def run(folder):
    results=[]
    with (folder/"scores.csv").open() as f:
        rows=list(csv.DictReader(f))
    for mode in ("fixed","euler"):
        a=np.full((3,16,2,9),np.nan)
        for r in rows:
            if r["method"]!=mode or r["remaining"]=="0":
                continue
            key=(int(r["model"])-143100,int(r["seed"])-145000,
                 (1,3).index(int(r["remaining"])),round(10*float(r["next_t"]))-1)
            assert np.isnan(a[key])
            a[key]=float(r["mmd_v"])
        assert np.isfinite(a).all()
        cal=a[:,:4].mean((0,1))
        shared=cal.mean(0).argmin()
        for i,k in enumerate((1,3)):
            best=cal[i].argmin()
            own=a[:,4:,i,best]
            common=a[:,4:,i,shared]
            diff=(own-common).mean(0)
            h=t.ppf(.975,11)*diff.std(ddof=1)/np.sqrt(12)
            results.append(dict(method=mode,k=k,own_s=(best+1)/10,shared_s=(shared+1)/10,
                                own=own.mean(),shared=common.mean(),diff=diff.mean(),
                                low=diff.mean()-h,high=diff.mean()+h,
                                wins=int(((own-common).mean(1)<0).sum())))
    with (folder/"budget.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,results[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__=="__main__":
    run(Path(sys.argv[1]))
