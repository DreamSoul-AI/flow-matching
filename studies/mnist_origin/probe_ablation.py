"""Replay the same Bayesian actions while varying which state carries forward."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bayesian_probe import ANCHOR, file_rows, finish, from_prefix, split_data, suffix
from long_step_defect import rms
from time_branches import advance, images, interval, load_models, predict, save, score, torch


BUDGET = 64
ARMS = ("no_probe","spend_probe_only","reuse_checkpoint_all","reuse_checkpoint_on_return","commit_probe")


def check_time(calls, expected):
    assert len(calls)==len(expected) and np.allclose(calls,expected,rtol=0,atol=1e-7)


def reference_landing(model,x,y,s):
    """Reference at the same time, using 16 steps from the prefix."""
    t = x.new_full((len(x),1),ANCHOR)
    span = s-t
    for j in range(16):
        following = ANCHOR+span*(j+1)/16
        x = advance(x,y,t,following)
        if j<15:
            y = model(x,following)
        t = following
    return x


def summarize(rows):
    comparisons = (("spend_probe_only","no_probe"),("reuse_checkpoint_all","spend_probe_only"),
                   ("commit_probe","reuse_checkpoint_all"),("commit_probe","reuse_checkpoint_on_return"),
                   ("commit_probe","no_probe"))
    stats = []
    for metric in ("clip","raw"):
        def scores(arm):
            return np.array([row[metric] for row in rows if row["arm"]==arm]).reshape(3,12)
        for arm,control in comparisons:
            a,b = scores(arm),scores(control)
            stats.append(dict(metric=metric,arm=arm,control=control,mean=a.mean(),baseline=b.mean(),
                              **interval(a-b)))
    return stats


@torch.inference_mode()
def run(weights,prior,evidence,source,out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    data,digest = images("t10k")
    protocol = json.loads((source/"split.json").read_text())
    assert digest==protocol["data_sha256"]
    batches = protocol["batches"][protocol["calibration_count"]:]
    routes = [r for r in file_rows(source/"paths.csv") if r["arm"]=="bayes_free" and int(r["nfe"])==BUDGET]
    old_score = {(int(r["model"]),int(r["seed"])):r for r in file_rows(source/"test.csv")
                 if r["arm"]=="bayes_free" and int(r["nfe"])==BUDGET}
    profile = file_rows(evidence/"error_profile.csv")
    axis,curvature = [np.array([float(r[key]) for r in profile]) for key in ("time","curvature")]
    sqrt = np.sqrt(curvature)
    area = np.r_[0.,np.cumsum(np.diff(axis)*(sqrt[1:]+sqrt[:-1])/2)]
    area /= area[-1]
    prefix_grid = ANCHOR*np.arange(BUDGET//8+1)/(BUDGET//8)
    rows,landing = [],[]
    for model_seed,model,calls in load_models(weights,prior):
        for batch in batches:
            seed = batch["seed"]
            target,initial,yy = split_data(data,batch)
            selected = sorted((r for r in routes if int(r["model"])==model_seed and int(r["seed"])==seed),
                              key=lambda r:int(r["sample"]))
            assert [int(r["sample"]) for r in selected]==list(range(len(initial)))
            probe = float(selected[0]["probe"])
            assert all(float(r["probe"])==probe for r in selected)
            first = np.array([float(r["next_t"]) for r in selected])
            first_t = initial.new_tensor(first)[:,None]
            back = (first_t<probe)
            calls.clear()
            x,y = from_prefix(model,initial,BUDGET)
            check_time(calls,prefix_grid)
            xp = advance(x,y,ANCHOR,probe)
            yp = predict(model,xp,probe)
            assert len(calls)==len(prefix_grid)+1 and abs(calls[-1]-probe)<1e-7
            direct = advance(x,y,ANCHOR,first_t)
            committed = advance(xp,yp,probe,first_t)
            slope_a = (y-x)/(1-ANCHOR)
            slope_p = (yp-xp)/(1-probe)
            torch.testing.assert_close(committed-direct,(first_t-probe)*(slope_p-slope_a),atol=2e-5,rtol=2e-5)
            calls.clear()
            ref = reference_landing(model,x,y,first_t)
            assert len(calls)==15
            gaps,direct_errors,committed_errors = (
                rms(delta).tolist() for delta in (committed-direct,direct-ref,committed-ref)
            )
            for i in range(len(initial)):
                landing.append(dict(model=model_seed,seed=seed,sample=i,probe=probe,next_t=first[i],
                                    back=int(back[i]),state_gap=gaps[i],
                                    direct_error=direct_errors[i],committed_error=committed_errors[i]))

            for arm in ARMS:
                charged_prefix = len(prefix_grid)+int(arm!="no_probe")
                remaining = BUDGET-charged_prefix
                calls.clear()
                if arm in ("no_probe","spend_probe_only"):
                    times = suffix(ANCHOR,remaining+1,axis,area)[1:]
                    if arm=="no_probe":
                        control_x,control_y = from_prefix(model,initial,BUDGET)
                        output = finish(model,control_x,control_y,ANCHOR,times)
                        check_time(calls,(*prefix_grid,*times))
                    else:
                        output = finish(model,x,y,ANCHOR,times)
                        check_time(calls,times)
                else:
                    times = suffix(first,remaining,axis,area)
                    if arm=="commit_probe":
                        output = finish(model,xp,yp,probe,times)
                        check_time(calls,times[0])
                    else:
                        first_state = direct if arm=="reuse_checkpoint_all" else torch.where(back,direct,committed)
                        first_endpoint = model(first_state,first_t)
                        output = finish(model,first_state,first_endpoint,first_t,times[:,1:])
                        check_time(calls,times[0])
                counted = len(calls) if arm=="no_probe" else charged_prefix+len(calls)
                assert counted==BUDGET and torch.isfinite(output).all()
                values = score(output,target,yy)
                if arm=="commit_probe":
                    for key in ("raw","clip"):
                        assert abs(values[key]-float(old_score[model_seed,seed][key]))<2e-4
                rows.append(dict(model=model_seed,seed=seed,nfe=BUDGET,arm=arm,**values))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"paired.csv",rows)
    save(out/"summary.csv",summarize(rows))
    save(out/"landing.csv",landing)
    (out/"meta.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,
                                                  torch=str(torch.__version__),threads=2),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("weights","prior","evidence","source","out"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    run(args.weights,args.prior,args.evidence,args.source,args.out)
