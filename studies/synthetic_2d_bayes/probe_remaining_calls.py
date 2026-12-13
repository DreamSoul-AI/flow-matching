"""Select one common next time from an identical prefix, then finish uniformly."""
import sys
from pathlib import Path

import numpy as np
from gradient_query_oracle import dump, inputs, interpolate, load_field, score, torch


@torch.inference_mode()
def probe(root, out):
    torch.set_num_threads(2)
    rows = []
    for i in (1,2,3):
        net = load_field(root/f"x1-low-v{i}/field.pt")
        for seed in range(162100,162116):
            r, d, y = inputs(seed)
            zero = torch.zeros_like(r)
            x = (r+net(r,zero))/2
            end = net(x,zero+.5)
            for method in ("fixed","euler"):
                for k in (1,3):
                    for j in range(1,10):
                        s = j/10
                        z = ((1-s)*r+s*end if method=="fixed" else interpolate(x,end,.5,s))
                        for step in range(k):
                            t = s+(1-s)*step/k
                            pred = net(z,zero+t)
                            if step+1 < k:
                                nxt = s+(1-s)*(step+1)/k
                                z = ((1-nxt)*r+nxt*pred if method=="fixed" else interpolate(z,pred,t,nxt))
                        u,v = score(pred,d,y)
                        rows.append(dict(model=i,seed=seed,split="cal" if seed<162104 else "test",
                                         method=method,remaining=k,s=s,v=v,u=u))
    dump(out/"tail.csv",rows)
    summary=[]
    for method in ("fixed","euler"):
        for k in (1,3):
            selected=[a for a in rows if a["method"]==method and a["remaining"]==k]
            arr=np.array([a["v"] for a in selected]).reshape(3,16,9)
            best=arr[:,:4].mean((0,1)).argmin()
            for j in range(9):
                summary.append(dict(method=method,remaining=k,s=(j+1)/10,selected=int(j==best),
                                    cal=arr[:,:4,j].mean(),test=arr[:,4:,j].mean()))
    dump(out/"tail_summary.csv",summary)


if __name__=="__main__":
    probe(Path(sys.argv[1]),Path(sys.argv[2]))
