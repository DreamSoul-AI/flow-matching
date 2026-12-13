"""Fresh paired seeds with frozen restart heads, rejection thresholds and 154-step baseline."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from train_ring_restart import (ARMS, I, K, SIZE, build, dump, fixed, mmd, nn, predict,
                                prefix, radii, replay, starts, target, torch)


def main(weights,out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False,parents=True)
    frozen, hashes = [],{}
    for seed in (94100,94101,94102):
        path = weights/f"{seed}.pt"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        # The first locally trained checkpoints saved thresholds as NumPy float64.
        with torch.serialization.safe_globals([np._core.multiarray.scalar,np.dtype,type(np.dtype("float64"))]):
            obj = torch.load(path,map_location="cpu",weights_only=True)
        nets = nn.ModuleList([build(d) for d in (4,4,1)])
        nets.load_state_dict(obj["weights"])
        frozen.append((seed,nets.eval(),obj))
    rows = []
    for seed in range(95100,95124):
        direction,r0 = starts([seed])
        features,nxt = prefix(r0)
        ref = target("ring",seed+10000)
        base = replay(nxt,np.full(SIZE,I+1))
        def record(fit,key,x,calls,gate):
            u,v = mmd(direction*x[:,None],ref)
            err = abs(x-radii(-np.expm1(-r0*r0/2))[1])
            rows.append(dict(seed=seed,fit=fit,method=key,nfe=np.mean(calls),jump=np.mean(gate),
                             u=u,v=v,mae=err.mean(),within=(err<=.01).mean()))
        record(0,"fixed250",base,250,0)
        record(0,"fixed154",fixed(r0,154),154,0)
        for fit,nets,obj in frozen:
            inp = torch.tensor((features-obj["mu"])/obj["sd"],dtype=torch.float32)
            for key,net,cut in zip(ARMS,nets,obj["cuts"]):
                j,risk = predict(net,inp)
                gate = risk<=cut
                x = base.copy()
                if gate.any():
                    x[gate] = replay(features[gate,2],j[gate])
                calls = np.where(gate,K-j+I+1,K)
                record(fit,key,x,calls,gate)
    dump(out/"paired.csv",rows)
    keys = list(dict.fromkeys(row["method"] for row in rows))
    def series(key):
        return np.array([np.mean([a["u"] for a in rows if a["seed"]==s and a["method"]==key])
                         for s in range(95100,95124)])
    summary = []
    for key in keys:
        metrics = {k:np.mean([a[k] for a in rows if a["method"]==key])
                   for k in ("nfe","jump","u","v","mae","within")}
        for control in ("fixed154","fixed250","initial","geometry"):
            d = series(key)-series(control)
            h = student.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            for stat,value in zip(("diff","lo","hi","wins"),(d.mean(),d.mean()-h,d.mean()+h,int((d<0).sum()))):
                metrics[stat+"_"+control] = value
        summary.append(dict(method=key,**metrics))
    dump(out/"summary.csv",summary)
    (out/"meta.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,hashes=hashes),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    main(args.weights,args.out)
