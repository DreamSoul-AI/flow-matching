"""Compare forward and return chords from the same initial noise."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from long_step_defect import rms
from time_branches import advance, load_models, predict, save, torch


LANDING = .2
VIA = (.1,.8)


def fine_reference(model,initial,endpoint,budget):
    state = initial
    prediction = endpoint
    for j in range(budget):
        t,s = LANDING*j/budget,LANDING*(j+1)/budget
        if j:
            prediction = predict(model,state,t)
        state = advance(state,prediction,t,s)
    return state


@torch.inference_mode()
def run(weights,prior,split,out):
    torch.set_num_threads(2)
    start = time.perf_counter()
    protocol = json.loads(split.read_text())
    batches = protocol["batches"][protocol["calibration_count"]:]
    rows = []
    for model_seed,model,calls in load_models(weights,prior):
        for batch in batches:
            seed = batch["seed"]
            z = torch.randn((len(batch["indices"]),784),generator=torch.Generator().manual_seed(seed))
            calls.clear()
            y0 = predict(model,z,0.)
            routes = {}
            for t in VIA:
                state = advance(z,y0,0.,t)
                y = predict(model,state,t)
                origin = (state-t*y)/(1-t)
                x = advance(state,y,t,LANDING)
                torch.testing.assert_close(origin-z,t/(1-t)*(y0-y),atol=2e-5,rtol=2e-5)
                common = (1-LANDING)*z+LANDING*y0
                torch.testing.assert_close(x-common,(LANDING-t)/(1-t)*(y-y0),atol=2e-5,rtol=2e-5)
                routes[t] = origin,x,y
            assert len(calls)==3 and np.allclose(calls,[0.,.1,.8],atol=1e-7)
            before = len(calls)
            coarse = fine_reference(model,z,y0,16)
            fine = fine_reference(model,z,y0,32)
            assert len(calls)-before==15+31
            a,xa,ya = routes[.1]
            b,xb,yb = routes[.8]
            values = torch.stack([rms(x) for x in (
                z, a-z, b-z, b-a, ya-y0, yb-y0, yb-ya, xa-z, xb-xa,
                xa-fine, xb-fine, coarse-fine,
            )],dim=1).numpy()
            fields = ("noise_rms","origin_a_vs_noise","origin_b_vs_noise","origin_b_vs_a",
                      "x1_a_vs_first","x1_b_vs_first","x1_b_vs_a","state_a_vs_noise","state_b_vs_a",
                      "state_a_vs_fine","state_b_vs_fine","fine16_vs_fine32")
            for i,measures in enumerate(values):
                rows.append(dict(model=model_seed,seed=seed,sample=i,**dict(zip(fields,measures))))
    summary = []
    for model in ("mean",*sorted({r["model"] for r in rows})):
        group = [r for r in rows if model=="mean" or model==r["model"]]
        for metric in fields:
            v = np.array([r[metric] for r in group])
            summary.append(dict(model=model,metric=metric,mean=v.mean(),median=np.median(v),
                                p10=np.quantile(v,.1),p90=np.quantile(v,.9)))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"paired.csv",rows)
    save(out/"summary.csv",summary)
    counts = {str(model):sum(r["model"]==model for r in rows) for model in sorted({r["model"] for r in rows})}
    (out/"meta.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,torch=str(torch.__version__),
                                                  samples_by_model=counts,seeds=[b["seed"] for b in batches],
                                                  calls_per_route=2,shared_calls=3),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","prior","split","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.weights,args.prior,args.split,args.out)
