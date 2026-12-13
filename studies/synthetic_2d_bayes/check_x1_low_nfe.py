from pathlib import Path
import sys, csv, json, hashlib
import numpy as np
from scipy.stats import t
from benchmark_low_nfe import BUDGETS, inputs, prefix, resume, solver, cached, dump, torch
from low_nfe_ring import load_field, TARGET


def check(weights):
    net=load_field(weights)
    x,_,_=inputs(115100)
    x=x[:64]
    y=torch.cat((x,-x),1)
    time=torch.full_like(x,.4)
    torch.testing.assert_close(net.endpoint(y,time).flip(1),net.endpoint(y.flip(1),time))
    for b in BUDGETS:
        z=prefix(net,x,b)
        assert torch.isfinite(z).all()
        u=torch.full_like(x,.75)
        r=z
        for i in range(b//2):
            s=u+(1-u)*i/(b//2)
            r=r+(1-u)/(b//2)*(net(r,s)-r)/(1-s)
        torch.testing.assert_close(r,resume(net,z,u,b),atol=2e-5,rtol=1e-5)
        dense=solver(net,x,2*b,"euler")
        for kind in ("tea","easy"):
            full,_=cached(net,x,b,kind,0.,[0.],strict=False)
            torch.testing.assert_close(full,dense,atol=2e-5,rtol=1e-5)


@torch.inference_mode()
def evaluate_clock(weights, seed):
    from benchmark_low_nfe import RESTART, TEST, score
    from low_nfe_ring import nn
    net = load_field(weights)
    for b in BUDGETS:
        state = torch.load(weights.parent / f"free-clock-{b}.pt", map_location="cpu", weights_only=True)
        head = nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,len(RESTART)))
        head.load_state_dict(state["weights"])
        head.eval()
        for s in TEST:
            x,direction,ref = inputs(s)
            calls = []
            hook = net.body.register_forward_hook(lambda module,args,result: calls.append(len(result)))
            try:
                z = prefix(net,x,b)
                inputs_norm = (torch.cat([x,z],1)-state["mu"])/state["sd"]
                times = torch.tensor(RESTART)[head(inputs_norm).argmax(1,keepdim=True)]
                end = resume(net,z,times,b)
            finally:
                hook.remove()
            assert calls == [len(x)]*b
            u,v = score(end,direction,ref)
            yield dict(nfe=b,seed=s,method="learn",actual=b,u=u,v=v,backbone=seed,stage="strict")


def main(root,weights_root):
    torch.set_num_threads(2)
    rows=[]
    additional=[]
    for i in range(3):
        seed=112100+i
        folder=root/f"seed{seed}"
        path=weights_root/f"x1-low-v{i+1}/field.pt"
        check(path)
        additional.extend(evaluate_clock(path,seed))
        for source,count in [(folder,12),(folder/"free",16)]:
            meta=json.loads((source/"meta.json").read_text())
            assert meta["target"]==TARGET and meta["sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
            data=list(csv.DictReader((source/"paired.csv").open()))
            for line in csv.DictReader((source/"summary.csv").open()):
                matches=[r for r in data if (r["nfe"],r["method"])==(line["nfe"],line["method"])]
                assert len(matches)==count and len({r["seed"] for r in matches})==count
                for col in ("u","v","actual"):
                    assert np.isclose(float(line[col]),np.mean([float(a[col]) for a in matches]))
            for item in data:
                rows.append(dict(item,backbone=seed,stage="strict" if count==12 else "free"))
    dump(root/"strict_learn.csv",additional)
    rows.extend(additional)
    summary=[]
    for stage in ("strict","free"):
        for b in BUDGETS:
            group=[a for a in rows if int(a["nfe"])==b and a["stage"]==stage]
            def values(method,col="u"):
                data=sorted([r for r in group if r["method"]==method],key=lambda a:(a["backbone"],a["seed"]))
                return np.array([float(r[col]) for r in data]).reshape(3,-1)
            for method in sorted(set(r["method"] for r in group)):
                score=values(method,"v").mean(1)
                record=dict(stage=stage,budget=b,method=method,actual=values(method,"actual").mean(),
                            v=score.mean(),v1=score[0],v2=score[1],v3=score[2])
                for other in ("euler","ab2","midpoint","shift","lookup","easy","tea"):
                    diff=values(method)-values(other)
                    d=diff.mean(0)
                    h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
                    for suffix,val in zip(("diff","lo","hi","models_won"),(d.mean(),d.mean()-h,d.mean()+h,int((diff.mean(1)<0).sum()))):
                        record[suffix+"_"+other]=val
                summary.append(record)
    dump(root/"combined.csv",summary)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path(".tmp"))
