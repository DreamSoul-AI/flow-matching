"""Frozen MNIST 2x2 intervention. Only the third call differs within a block."""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import t
from evaluate import Endpoint, SEEDS, images, kernel, torch


def save(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def previous(folder):
    with (folder/"scores.csv").open() as stream:
        return {(int(r["model"]),int(r["seed"]),int(r["remaining"]),float(r["next_t"])):float(r["mmd_v"])
                for r in csv.DictReader(stream) if r["method"]=="fixed" and int(r["remaining"])}


def simulate(net, noise, mix, query, tail):
    pred = net(noise, noise.new_zeros(len(noise),1))
    for a,q in ((.5,.5),(mix,query),*((v,v) for v in tail)):
        state = (1-a)*noise + a*pred
        pred = net(state, noise.new_full((len(noise),1),q))
    assert torch.isfinite(pred).all()
    return pred


def summarize(rows):
    scores=[]
    effects=[]
    for block in ("one","three","three_alt"):
        for scale in ("raw","clip"):
            vals=np.full((3,12,4),np.nan)
            for r in rows:
                if r["block"]==block and r["split"]=="test":
                    vals[SEEDS.index(r["model"]),r["seed"]-145004,r["arm"]]=r[scale]
            assert np.isfinite(vals).all()
            for index,m in enumerate((*SEEDS,"mean")):
                x=vals[index] if index<3 else vals.mean(0)
                a,b,c,d=x.T
                tag=dict(block=block,scale=scale,model=m)
                scores.append(dict(**tag,base=a.mean(),mix=b.mean(),query=c.mean(),both=d.mean()))
                for label,diff in (("mix-base",b-a),("query-base",c-a),("both-base",d-a),
                                   ("both-mix",d-b),("both-query",d-c),("interaction",d-b-c+a)):
                    half=t.ppf(.975,11)*diff.std(ddof=1)/np.sqrt(12)
                    effects.append(dict(**tag,contrast=label,delta=diff.mean(),lo=diff.mean()-half,
                                        hi=diff.mean()+half,negative=int((diff<0).sum())))
    return scores,effects


@torch.inference_mode()
def run(root, prior, out):
    torch.set_num_threads(2)
    start=time.perf_counter()
    data,digest=images("t10k")
    assert json.loads((prior/"eval.json").read_text())["test_sha256"]==digest
    old=[previous(prior),previous(prior/"clip")]
    perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(144000))
    blocks=[("one",1,.4,[]),("three",3,.3,[.5+.5*i/3 for i in (1,2)]),
            ("three_alt",3,.3,[.3+.7*i/3 for i in (1,2)])]
    rows=[]
    checks=[]
    for m in SEEDS:
        path=root/f"{m}.pt"
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha==json.loads((prior/f"{m}.json").read_text())["weights_sha256"]
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        assert checkpoint["target"]=="paired_x1"
        net=Endpoint().eval().requires_grad_(False)
        net.load_state_dict(checkpoint["weights"])
        calls=[]
        net.register_forward_hook(lambda module,args,result:calls.append((args[0],args[1])))
        for j in range(16):
            seed=145000+j
            target=data[perm[512*j:512*j+256]]
            noise=torch.randn(target.shape,generator=torch.Generator().manual_seed(seed))
            yy=kernel(target,target)
            for block,k,s,tail in blocks:
                for arm,(a,q) in enumerate(((.5,.5),(s,.5),(.5,s),(s,s))):
                    calls.clear()
                    x=simulate(net,noise,a,q,tail)
                    assert len(calls)==2+k and all(len(u)==256 for u,_ in calls)
                    assert all((u==v).all() for (_,u),v in zip(calls,[0.,.5,q,*tail]))
                    if arm==0:
                        baseline=calls.copy()
                    else:
                        for l in (0,1):
                            assert torch.equal(calls[l][0],baseline[l][0])
                        assert torch.equal(calls[2][0],baseline[2][0])==(a==.5)
                    values=[float(1000*(kernel(z,z)+yy-2*kernel(z,target))) for z in (x,x.clamp(-1,1))]
                    if (arm==0 and block!="three_alt") or (arm==3 and block!="three"):
                        for val,table in zip(values,old):
                            checks.append(abs(val-table[m,seed,k,a]))
                    rows.append(dict(model=m,seed=seed,split="cal" if j<4 else "test",block=block,
                                     arm=arm,mix=a,query=q,nfe=len(calls),raw=values[0],clip=values[1],
                                     outside=float((x.abs()>1).float().mean())))
    assert len(checks)==384 and max(checks)<1e-5
    scores,effects=summarize(rows)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"paired.csv",rows)
    save(out/"scores.csv",scores)
    save(out/"effects.csv",effects)
    meta=dict(seconds=time.perf_counter()-start,torch=torch.__version__,numpy=np.__version__,
              test_sha256=digest,replay_count=len(checks),max_replay_delta=max(checks))
    (out/"meta.json").write_text(json.dumps(meta,indent=2))
    print(meta)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
