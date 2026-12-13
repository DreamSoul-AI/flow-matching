"""Frozen v4 trajectories. Diagnose time estimates without feeding them back."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from eval_clock_mmd import dump
from learn_decisions import BASE, K, endpoint, flow
from train_clock_heads import examples, heads, torch
import numpy as np

CAL = range(47100, 47108)
TEST = range(48100, 48108)
N = 128
BINS = 10


@torch.inference_mode()
def predict(net, x0, x):
    p = net(torch.tensor(np.column_stack((x0, x)), dtype=torch.float32)).softmax(1)
    return p.numpy() @ (np.arange(101)/100)


def observe(net, seeds):
    x0 = np.vstack([np.random.default_rng(s).standard_normal((N, 2)) for s in seeds])
    x0.setflags(write=False)
    x = x0.copy()
    field = flow("ring")
    end, _ = endpoint("ring", x0)
    d = end-x0
    denom = (d*d).sum(1)
    assert np.all(denom > 0)
    rows = []
    for t, nxt in zip(BASE[:-1], BASE[1:]):
        q = t+.0005
        v = field(x, np.full(len(x), q))
        z = x+(1-q)*v
        raw = ((z-x0)*d).sum(1)/denom
        np.testing.assert_allclose(x0+raw[:, None]*d, z, atol=1e-10)
        rows.append([predict(net,x0,x),predict(net,x0,z),raw])
        x = x+(nxt-t)*v
    assert len(rows) == K == 250 and np.isfinite(rows).all()
    return np.stack(rows).transpose(1,0,2)


def bin_id(p):
    return np.minimum((p*BINS).astype(int), BINS-1)


def calibrate(p, raw):
    # Absolute loss -> median. Shrink sparse cells back to the step-only estimate.
    y = raw.clip(0,1)
    step = np.median(y, axis=1)
    table = np.repeat(step[:,None], BINS, axis=1)
    ids = bin_id(p)
    for i in range(K):
        for j in range(BINS):
            values = y[i,ids[i] == j]
            if len(values) >= 16:
                table[i,j] = np.median(values)
    return step, table


def main(args):
    start = time.perf_counter()
    torch.set_num_threads(2)
    path = args.weights
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != json.loads(args.record.read_text())["ring"]["sha256"]:
        raise ValueError("Unexpected Ring checkpoint")
    nets = heads()
    nets.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    net = nets.eval()[1]
    torch.manual_seed(49100)
    (_, anchor), label = examples("ring",8192)
    a,b = anchor.numpy()[:,:2],anchor.numpy()[:,2:]
    clean = np.abs(predict(net,a,b)-label.numpy()/100).mean()
    np.testing.assert_allclose(predict(net,a[:32],b[:32])[::-1],
                               predict(net,a[:32][::-1],b[:32][::-1]),atol=1e-6)
    _, p, y = observe(net,CAL)
    step, table = calibrate(p,y)
    x_time, z_time, raw = observe(net,TEST)
    y = raw.clip(0,1)
    adjusted = table[np.arange(K)[:,None],bin_id(z_time)]
    stats = dict(current_vs_t=abs(x_time-BASE[:-1,None]),below_zero=(raw<0),above_one=(raw>1),
                 constant_one=1-y,posterior=abs(z_time-y),step_only=abs(step[:,None]-y),
                 step_posterior=abs(adjusted-y))
    rows = []
    for j,seed in enumerate([*TEST,"all"]):
        s = slice(j*N,(j+1)*N) if seed!="all" else slice(None)
        for lo,hi in [(0,50),(50,100),(100,150),(150,200),(200,250),(0,250)]:
            rows.append(dict(seed=seed,first=lo+1,last=hi,n=y[lo:hi,s].size,
                             **{k:v[lo:hi,s].mean() for k,v in stats.items()}))
    args.out.mkdir(exist_ok=False,parents=True)
    dump(args.out/"metrics.csv",rows)
    np.savez_compressed(args.out/"diagnostic.npz",x_time=x_time,z_time=z_time,raw=raw,
                        t=BASE[:-1],step=step,table=table)
    info = dict(seconds=time.perf_counter()-start,sha256=sha,interpolation_mae=clean)
    (args.out/"info.json").write_text(json.dumps(info,indent=2))
    print(info,rows[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","record","out"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
