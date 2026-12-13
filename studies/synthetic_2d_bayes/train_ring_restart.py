"""Train frozen-field single-jump classifiers and calibrate abstention on Ring."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from ring_skip import BASE, K, SIZE, dump, fixed, mmd, nn, step, target, torch
from ring_skip_oracle import continuation, radii, replay

I = 125
J = np.arange(151,K)
ARMS = ("geometry","outcome","initial")
TRAIN, CAL, TEST = range(91100,91108), range(92100,92104), range(93100,93112)


def starts(seeds):
    noise = np.vstack([np.random.default_rng(s).standard_normal((SIZE,2)) for s in seeds])
    r0 = np.linalg.norm(noise,axis=1)
    return noise/r0[:,None],r0


def prefix(r0):
    x = r0.copy()
    for i in range(I+1):
        t = BASE[i]
        v = step(x,np.full_like(x,t))
        if i == I:
            z = x+(1-t-.0005)*v
            assert np.all((z>0)&(z<5))
            return np.column_stack((r0,x,z,v)),x+(BASE[i+1]-t)*v
        x += (BASE[i+1]-t)*v


def labels(f,nxt,mesh,table):
    z = f[:,2]
    goal = radii(-np.expm1(-f[:,0]**2/2))[1]
    path = []
    x = nxt.copy()
    for j in range(I+1,K):
        if j>=J[0]:
            path.append(x.copy())
        x += (BASE[j+1]-BASE[j])*step(x,np.full_like(x,BASE[j]))
    geom = abs(np.stack(path)-z).argmin(0)
    err = abs(np.stack([np.interp(z,mesh,table[j]) for j in J])-goal)
    assert np.isfinite(err).all()
    best = err.argmin(0)
    ys = np.stack((geom,best,best))
    bad = err[ys,np.arange(len(z))]>.01
    return torch.tensor(ys),torch.tensor(bad,dtype=torch.float32)


def build(dim):
    return nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,len(J)+1))


def fit(f,y,bad,seed):
    torch.manual_seed(seed)
    nets = nn.ModuleList([build(d) for d in (4,4,1)])
    opt = torch.optim.AdamW(nets.parameters(),lr=.003,weight_decay=.0001)
    for _ in range(1800):
        idx = torch.randint(len(f),(256,))
        loss = 0
        for a,net in enumerate(nets):
            p = net(f[idx,:net[0].in_features])
            loss += nn.functional.cross_entropy(p[:,:-1],y[a,idx])
            loss += nn.functional.binary_cross_entropy_with_logits(p[:,-1],bad[a,idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return nets.eval()


@torch.inference_mode()
def predict(net,f):
    p = net(f[:,:net[0].in_features])
    return J[p[:,:-1].argmax(1).numpy()],p[:,-1].sigmoid().numpy()


def threshold(z,r0,j,risk):
    goal = radii(-np.expm1(-r0*r0/2))[1]
    good = abs(replay(z,j)-goal)<=.01
    valid = [c for c in np.linspace(0,1,101) if (risk<=c).sum()>=128 and good[risk<=c].mean()>=.99]
    return float(max(valid,default=-1.))


def run(root,out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    root.mkdir(exist_ok=False,parents=True)
    out.mkdir(exist_ok=False,parents=True)
    f,x = prefix(starts(TRAIN)[1])
    mu,sd = f.mean(0),f.std(0)
    def transform(data):
        return torch.tensor((data-mu)/sd,dtype=torch.float32)
    y,bad = labels(f,x,*continuation(8193))
    fc,_ = prefix(starts(CAL)[1])
    pools = []
    for seed in (94100,94101,94102):
        nets = fit(transform(f),y,bad,seed)
        cuts = [threshold(fc[:,2],fc[:,0],*predict(net,transform(fc))) for net in nets]
        torch.save(dict(weights=nets.state_dict(),mu=mu.tolist(),sd=sd.tolist(),cuts=cuts),root/f"{seed}.pt")
        pools.append((seed,nets,cuts))
        print("frozen",seed,cuts,flush=True)
    training = time.perf_counter()-start
    direction,r0 = starts(TEST)
    features,nxt = prefix(r0)
    z = features[:,2]
    base = replay(nxt,np.full(len(nxt),I+1))
    np.testing.assert_allclose(base[:16],fixed(r0[:16],K),atol=1e-12)
    refs = [target("ring",s+10000) for s in TEST]
    records = []
    cache = {K:base}
    def record(seed,key,x,calls,gate,cut):
        goal = radii(-np.expm1(-r0*r0/2))[1]
        for b,s in enumerate(TEST):
            sl = slice(b*SIZE,(b+1)*SIZE)
            u,v = mmd(direction[sl]*x[sl,None],refs[b])
            e = abs(x[sl]-goal[sl])
            records.append(dict(fit=seed,method=key,test=s,nfe=calls[sl].mean(),jump=gate[sl].mean(),
                                threshold=cut,u=u,v=v,mae=e.mean(),within=(e<=.01).mean()))
    def baseline(n):
        if n not in cache:
            cache[n] = fixed(r0,n)
            record(0,"fixed"+str(n),cache[n],np.full(len(r0),n),np.zeros(len(r0)),0)
    record(0,"fixed250",base,np.full(len(r0),K),np.zeros(len(r0)),0)
    baseline(153)
    for seed,nets,cuts in pools:
        for net,key,cut in zip(nets,ARMS,cuts):
            j,risk = predict(net,transform(features))
            np.testing.assert_array_equal(predict(net,transform(features[::-1].copy()))[0][::-1],j)
            end = replay(z,j)
            for suffix,gate in [("",np.ones(len(j),dtype=bool)),("_gate",risk<=cut)]:
                calls = np.where(gate,I+1+K-j,K)
                assert np.all((calls>=127)&(calls<=250))
                baseline(int(round(calls.mean())))
                record(seed,key+suffix,np.where(gate,end,base),calls,gate,cut)
    for key in sorted({a["method"] for a in records if a["fit"]}):
        baseline(round(np.mean([a["nfe"] for a in records if a["method"]==key])))
    dump(out/"paired.csv",records)
    summary = []
    for key in dict.fromkeys(row["method"] for row in records):
        sub = [a for a in records if a["method"]==key]
        row = {col:np.mean([a[col] for a in sub]) for col in ("nfe","jump","u","v","mae","within")}
        # Average fits within each test seed before paired inference.
        for tag,other in [("matched","fixed"+str(round(row["nfe"]))),("base","fixed250"),("initial","initial_gate")]:
            def grouped(method):
                return np.array([np.mean([a["u"] for a in records if a["method"]==method and a["test"]==s]) for s in TEST])
            d = grouped(key)-grouped(other)
            assert np.isfinite(d).all()
            h = student.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            for stat,val in zip(("diff","lo","hi","wins"),(d.mean(),d.mean()-h,d.mean()+h,int((d<0).sum()))):
                row[stat+"_"+tag] = val
        summary.append(dict(method=key,**row))
    dump(out/"summary.csv",summary)
    info = dict(train_seconds=training,total_seconds=time.perf_counter()-start,torch=str(torch.__version__),
                numpy=np.__version__,device="cpu",bad_fraction=bad.mean(1).tolist())
    (out/"info.json").write_text(json.dumps(info,indent=2))
    print(info)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    run(args.weights,args.out)
