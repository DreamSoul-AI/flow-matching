"""CPU transductive oracle. Optimize per-example query times, never model weights."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from benchmark_low_nfe import inputs, solver, score
from eval_clock_mmd import SCALES, dump, target
from low_nfe_ring import load_field, torch


def interpolate(x, end, t, s):
    origin = (x - t * end) / (1 - t)
    return (1 - s) * origin + s * end


def rollout(model, r, times):
    """The first query is at zero. The final update lands at one without a query."""
    x = r
    for i, t in enumerate(times):
        end = model(x, t)
        if i + 1 == len(times):
            return end
        x = interpolate(x, end, t, times[i + 1])


def fixed_origin(model, r, times):
    """Keep each original noise vector through all endpoint refinements."""
    x = r
    for i, t in enumerate(times):
        end = model(x, t)
        if i + 1 == len(times):
            return end
        s = times[i + 1]
        x = (1 - s) * r + s * end


def query_only(model, r, times):
    x = r
    for j, q in enumerate(times):
        x = x + (model(x, q) - x) / (len(times)-j)
    return x


def kernel(x, y):
    d = (x.square().sum(1)[:, None] + y.square().sum(1)[None, :] - 2*x@y.T).clamp_min(0)
    return sum(torch.exp(d*(-.5/s**2)).mean() for s in SCALES)/len(SCALES)


def limit_reverse(times):
    # Restrict negative Euler coefficients to [-1, 0]. Forward steps are unchanged.
    path = [times[0]]
    for t in times[1:]:
        path.append(torch.maximum(t, 2 * path[-1] - 1))
    return torch.stack(path)


def optimize(model, r, direction, ref, start, mono, run, bounded=False):
    q = (start[1:] if run is not query_only else start).clone().requires_grad_()
    opt = torch.optim.Adam([q], lr=.025)
    best = float("inf")
    for step in range(31):
        t = q.sort(0).values if mono else q
        if run is not query_only:
            t = torch.cat([torch.zeros_like(start[:1]), t])
        if bounded:
            t = limit_reverse(t)
        x = run(model, r, t)*direction
        loss = 1000*(kernel(x,x)-2*kernel(x,ref))
        if loss.item() < best:
            best, saved = loss.item(), t.detach().clone()
        if step < 30:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.isfinite(q.grad).all()
            opt.step()
            with torch.no_grad():
                q.clamp_(0,.999)
    return best, saved


def main(weights, out, run=rollout, bounded=False):
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    model = load_field(weights)
    tic = time.perf_counter()
    rows, schedules = [], {}
    for b in (4,8):
        for seed in range(126100,126106):
            r, direction, test = inputs(seed)
            fit = target("ring",seed+20000)
            d, ref = [torch.tensor(a,dtype=r.dtype) for a in (direction,fit)]
            base = torch.arange(b,dtype=r.dtype)[:,None,None].expand(-1,len(r),1)/b
            if run is not fixed_origin:
                torch.testing.assert_close(run(model,r,base),solver(model,r,b,"euler"),atol=2e-5,rtol=1e-5)
            gen = torch.Generator().manual_seed(seed+b)
            starts = [base,torch.rand(base.shape,generator=gen)*.999]
            arms = {"uniform" if run is fixed_origin else "euler": base}
            for name in ("mono","free"):
                choices = [optimize(model,r,d,ref,s,name=="mono",run,bounded) for s in starts]
                arms[name] = min(choices,key=lambda pair:pair[0])[1]
            arms["sorted_free"] = arms["free"].sort(0).values
            for name,t in arms.items():
                assert torch.isfinite(t).all() and t.min() >= 0 and t.max() < 1
                if run is not query_only:
                    assert (t[0] == 0).all()
                if bounded:
                    assert (t[1:] >= 2*t[:-1]-1).all()
                x = run(model,r,t)
                delta = t[1:]-t[:-1]
                if name != "free":
                    assert delta.min() >= 0
                u,v = score(x,direction,test)
                schedules[f"{seed}_{b}_{name}"] = t.squeeze(-1).numpy()
                rows.append(dict(seed=seed,budget=b,method=name,fit_v=score(x,direction,fit)[1],
                                 test_u=u,test_v=v,reverse=(delta.min(0).values < -.01).float().mean().item()))
            print(b,seed,[round(a["test_v"],5) for a in rows[-4:]],flush=True)
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    np.savez_compressed(out/"queries.npz",**schedules)
    dump(out/"paired.csv",rows)
    meta=dict(mode=run.__name__,bounded=bounded,seconds=time.perf_counter()-tic,sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
              torch=torch.__version__,numpy=np.__version__,dtype=str(r.dtype),threads=torch.get_num_threads())
    (out/"meta.json").write_text(json.dumps(meta,indent=2))
    print(meta)


def compare(weights, out, run=rollout):
    torch.set_num_threads(2)
    model = load_field(weights)
    saved = np.load(out/"queries.npz")
    rows = []
    for b,shift in [(4,2.),(8,4.)]:  # Previously calibrated for backbone 112100.
        for seed in range(126100,126106):
            r,d,y = inputs(seed)
            for method in ("ab2","shift","mono","free"):
                if method in ("mono","free"):
                    x = run(model,r,torch.tensor(saved[f"{seed}_{b}_{method}"])[:,:,None])
                else:
                    x = solver(model,r,b,method,shift if method=="shift" else 1.)
                u,v = score(x,d,y)
                rows.append(dict(seed=seed,budget=b,method=method,test_u=u,test_v=v))
    dump(out/"controls.csv",rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--bounded", action="store_true", help="Limit backward Euler coefficient to -1")
    modes.add_argument("--query-only", action="store_true", help="Replay the earlier fixed-step experiment")
    parser.add_argument("--fixed-origin", action="store_true", help="Reuse original noise when interpolating")
    args = parser.parse_args()
    if args.fixed_origin and args.query_only:
        parser.error("--fixed-origin requires actual interpolation")
    run = fixed_origin if args.fixed_origin else (query_only if args.query_only else rollout)
    main(args.weights, args.out, run, args.bounded)
    compare(args.weights, args.out, run)
