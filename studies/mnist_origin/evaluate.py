"""Compare interpolation origins with a frozen x1 predictor and paired MNIST batches."""
import csv
import hashlib
import json
import time
from pathlib import Path

from train import Endpoint, SEEDS, images, torch


def kernel(x, y):
    dist = torch.cdist(x, y).square().div_(784)
    return sum(torch.exp(-dist/(2*s*s)).mean() for s in (.25,.5,1.,2.))/4


def sample(net, init, grid, mode, seed):
    x = init
    prev = None
    rng = torch.Generator().manual_seed(seed+10000)
    for i,t in enumerate(grid):
        pred = net(x, x.new_full((len(x),1),t))
        s = grid[i+1] if i+1<len(grid) else 1.
        if mode == "ab2":
            v = (pred-x)/(1-t)
            x = x+(s-t)*(v if prev is None else 1.5*v-.5*prev)
            prev = v
        elif s == 1:
            x = pred
        elif mode == "fixed":
            x = (1-s)*init+s*pred
        elif mode == "fresh":
            x = (1-s)*torch.randn(init.shape,generator=rng)+s*pred
        elif mode == "euler":
            new = (1-s)*(x-t*pred)/(1-t)+s*pred
            torch.testing.assert_close(new,x+(s-t)*(pred-x)/(1-t),rtol=1e-5,atol=1e-5)
            x = new
        else:
            raise ValueError(mode)
    assert torch.isfinite(x).all()
    return x


@torch.inference_mode()
def run(root,out,clip=False):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    start=time.perf_counter()
    data,digest=images("t10k")
    indices=torch.randperm(len(data),generator=torch.Generator().manual_seed(144000))
    rows=[]
    for m in SEEDS:
        path=root/f"{m}.pt"
        record=json.loads((root/f"{m}.json").read_text())
        assert record["weights_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
        ck=torch.load(path,map_location="cpu",weights_only=True)
        assert ck["target"]=="paired_x1"
        net=Endpoint().eval().requires_grad_(False)
        net.load_state_dict(ck["weights"])
        calls=[]
        net.register_forward_hook(lambda mod,args,x: calls.append(len(x)))
        for j in range(16):
            seed=145000+j
            y=data[indices[512*j:512*j+256]]
            ref=data[indices[512*j+256:512*j+512]]
            x0=torch.randn(y.shape,generator=torch.Generator().manual_seed(seed))
            yy=kernel(y,y)
            def add(x,mode,b,k,s):
                if clip:
                    x=x.clamp(-1,1)
                v=1000*(kernel(x,x)+yy-2*kernel(x,y))
                rows.append(dict(model=m,seed=seed,split="cal" if j<4 else "test",method=mode,
                                 nfe=b,remaining=k,next_t=s,mmd_v=float(v),
                                 diversity=float(x.var(0).mean()/y.var(0).mean()),
                                 outside=float((x.abs()>1).float().mean())))
            def evaluate(mode,grid,k=0,s=0.):
                calls.clear()
                x=sample(net,x0,grid,mode,seed)
                assert calls==[len(x0)]*len(grid)
                add(x,mode,len(grid),k,s)
                return x
            add(ref,"real",0,0,0.)
            for b in (2,4,8,16):
                grid=[i/b for i in range(b)]
                a=evaluate("fixed",grid)
                c=evaluate("euler",grid)
                if b==2:
                    torch.testing.assert_close(a,c)
                evaluate("fresh",grid)
                evaluate("ab2",grid)
            for k in (1,3):
                for step in range(1,10):
                    s=step/10
                    grid=[0.,.5]+[s+(1-s)*i/k for i in range(k)]
                    for mode in ("fixed","euler"):
                        evaluate(mode,grid,k,s)
        print(m,len(rows),time.perf_counter()-start,flush=True)
    with (out/"scores.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out/"eval.json").write_text(json.dumps(dict(clip=clip,seconds=time.perf_counter()-start,test_sha256=digest),indent=2))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--clip",action="store_true")
    args=parser.parse_args()
    run(args.root,args.out,args.clip)
