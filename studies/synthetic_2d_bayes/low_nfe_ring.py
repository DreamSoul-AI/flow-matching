"""CPU Ring x1 prediction with a rotation-equivariant output and cached residuals."""
import argparse
import json
import time
from pathlib import Path

from eval_clock_mmd import torch
from torch import nn
import numpy as np

TARGET = "paired_x1_vector"


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(1,64)
        self.temb = nn.Sequential(nn.Linear(1,64),nn.SiLU(),nn.Linear(64,128))
        self.norm = nn.LayerNorm(64,elementwise_affine=False)
        self.body = nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,128),
                                  nn.SiLU(),nn.Linear(128,64))
        self.head = nn.Linear(64,1)

    def prepare(self,x,t):
        h = self.embed(x.abs())
        scale,shift = self.temb(torch.full_like(x,t)).chunk(2,dim=-1)
        return h,self.norm(h)*(1+scale)+shift

    def forward(self,x,t):
        h = self.embed(x.abs())
        scale,shift = self.temb(t).chunk(2,dim=-1)
        return x.sign()*self.head(h+self.body(self.norm(h)*(1+scale)+shift))

    def endpoint(self,x,t):
        r = torch.linalg.vector_norm(x,dim=1,keepdim=True)
        return x/r.clamp_min(1e-12)*self(r,t)


def load_field(path):
    ckpt = torch.load(path,map_location="cpu",weights_only=True)
    if ckpt.get("target") != TARGET:
        raise ValueError("Expected a paired x1 model. Legacy velocity checkpoints are incompatible.")
    net = Field()
    net.load_state_dict(ckpt["weights"])
    return net.eval().requires_grad_(False)


def train(root,seed=112100):
    root.mkdir(exist_ok=False,parents=True)
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # Keep the previous t proposal, with genuine paired 2D endpoints.
    n = 131072
    t = rng.uniform(0,1,n)
    t[:n//4] = rng.uniform(.85,1,n//4)
    x0 = rng.standard_normal((n,2))
    angle = rng.uniform(0,2*np.pi,n)
    x1 = rng.normal(2,.08,(n,1))*np.column_stack((np.cos(angle),np.sin(angle)))
    x = (1-t[:,None])*x0+t[:,None]*x1
    data = torch.tensor(np.column_stack((x,t,x1)),dtype=torch.float32)
    net = Field()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,5000,eta_min=.00005)
    for _ in range(5000):
        a,b,c = data[torch.randint(n-4096,(512,))].split([2,1,2],1)
        loss = (net.endpoint(a,b)-c).square().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.inference_mode():
        a,b,c = data[-4096:].split([2,1,2],1)
        errors = (net.endpoint(a,b)-c).square().sum(1)
        meta = dict(target=TARGET,seed=seed,seconds=time.perf_counter()-start,
                    holdout_vector_rmse=errors.mean().sqrt().item(),
                    rmse_quarters=[errors[(b[:,0]*4).long()==i].mean().sqrt().item() for i in range(4)])
        print(meta,flush=True)
        (root/"training.json").write_text(json.dumps(meta,indent=2))
        torch.save(dict(target=TARGET,weights=net.state_dict(),seed=seed),root/"field.pt")


def relative(y,prev):
    return float((y-prev).abs().mean()/prev.abs().mean().clamp_min(1e-8))


@torch.inference_mode()
def cached(net,r,budget,mode,threshold=0.,poly=None,strict=True):
    # Batch-wide refresh, preserve the final evaluation and force exactly B calls.
    x = r.clone()
    n,used,acc,forced = 2*budget,0,0.,0
    rate = 0.
    for i in range(n):
        if mode=="tea":
            h,m = net.prepare(x,i/n)
            if i and poly is not None:
                acc += float(np.polyval(poly,relative(m,last_m)))
        if mode=="easy" and i:
            acc += rate*float((x-last_x).abs().mean()/last_y.abs().mean().clamp_min(1e-8))
        required = i==0 or i==n-1 or (mode=="easy" and i==1)
        want = required or acc>=threshold
        full = (required or budget-used>=n-i or (want and budget-used>1)) if strict else want
        forced += int(full!=want)
        if full:
            if mode=="tea":
                residual = net.body(m)
                y = x.sign()*net.head(h+residual)
            else:
                y = net(x,torch.full_like(x,i/n))
                if i:
                    rate = float((y-full_y).abs().mean()/(x-full_x).abs().mean().clamp_min(1e-8))
                full_x,full_y,delta = x,y,y-x
            used += 1
            acc = 0.
        elif mode=="tea":
            y = x.sign()*net.head(h+residual)
        else:
            y = x+delta
        if mode=="tea":
            last_m = m
        last_x,last_y = x,y
        x = y if i==n-1 else x+(y-x)/(n-i)
    assert (not strict or used==budget) and torch.isfinite(x).all()
    return x,forced


@torch.inference_mode()
def coefficients(net,r,budget):
    # Adjacent differences measured on an uncached trajectory only.
    x = r.clone()
    trace = []
    for i in range(2*budget):
        h,m = net.prepare(x,i/(2*budget))
        y = x.sign()*net.head(h+net.body(m))
        if i:
            trace.append((relative(m,prev_m),relative(y,prev_y)))
        prev_m,prev_y = m,y
        x = x+(y-x)/(2*budget-i)
    return trace


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--seed",type=int,default=112100)
    torch.set_num_threads(2)
    args = parser.parse_args()
    train(args.out,args.seed)
