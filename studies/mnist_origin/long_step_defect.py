"""Measure long-trajectory interpolation errors and replay a budget-neutral step rule."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from calibrate_euler_grid import SHIFTS, grid
from evaluate import sample
from time_branches import advance, images, interval, kernel, load_models, predict, save, score, torch


BUDGETS = (32, 64, 128)
ANCHORS = (.25, .5, .75, .875, .9375)
STRENGTHS = (0., .5, 1.)


def rms(x):
    return x.square().mean(1).sqrt()


def uniform_states(model, initial, budget):
    state = initial
    previous = None
    for j in range(budget):
        t = j/budget
        endpoint = predict(model,state,t)
        velocity = (endpoint-state)/(1-t)
        if t in ANCHORS:
            yield t,state,endpoint,velocity,previous
        state = advance(state,endpoint,t,(j+1)/budget)
        previous = velocity


def subdivide(model, state, endpoint, t, h, pieces):
    x = state
    y = endpoint
    for j in range(pieces):
        left,right = t+h*j/pieces,t+h*(j+1)/pieces
        if j:
            y = predict(model,x,left)
        x = advance(x,y,left,right)
    return x


def diagnostics(model, initial, budget, calls):
    h = 1/budget
    records = []
    calls.clear()
    anchors = list(uniform_states(model,initial,budget))
    assert len(calls)==budget
    for t,x,y,velocity,previous in anchors:
        single = advance(x,y,t,t+h)
        half = subdivide(model,x,y,t,h,2)
        reference = subdivide(model,x,y,t,h,8)
        fine = subdivide(model,x,y,t,h,16)
        estimate_then = .5*h*rms(velocity-previous)
        estimate_now = rms(single-half)
        error_one = rms(single-fine)
        error_half = rms(half-fine)
        finer_delta = rms(fine-reference)
        def corr(a,b):
            return float(spearmanr(a.numpy(),b.numpy()).statistic)
        records.append(dict(time=t,move=float(rms(single-x).mean()),
                            previous_defect=float(estimate_then.mean()),half_defect=float(estimate_now.mean()),
                            single_error=float(error_one.mean()),two_half_error=float(error_half.mean()),
                            reference_delta=float(finer_delta.mean()),previous_rho=corr(estimate_then,error_one),
                            half_rho=corr(estimate_now,error_one),
                            two_half_better=float((error_half<error_one).float().mean())))
    return records


def adaptive(model, initial, budget, strength):
    x = initial
    current = x.new_zeros((len(x),1))
    previous = last_h = running_curvature = None
    smallest_fraction = largest_fraction = 1.
    for i in range(budget):
        remaining = budget-i
        endpoint = model(x,current)
        if remaining==1:
            return endpoint,smallest_fraction,largest_fraction
        velocity = (endpoint-x)/(1-current)
        step = (1-current)/remaining
        if previous is not None:
            curvature = rms(velocity-previous)[:,None]/last_h
            if running_curvature is None:
                running_curvature = curvature
            multiplier = ((running_curvature+1e-6)/(curvature+1e-6)).pow(.5*strength).clamp(.5,1.5)
            step = step*multiplier
            running_curvature = .8*running_curvature+.2*curvature
            smallest_fraction = min(smallest_fraction,float(multiplier.min()))
            largest_fraction = max(largest_fraction,float(multiplier.max()))
        following = current+step
        assert (following>current).all() and (following<1).all()
        x = advance(x,endpoint,current,following)
        previous,last_h,current = velocity,step,following


def summarize(rows):
    result = []
    for budget in BUDGETS:
        for metric in ("clip","raw"):
            def values(arm):
                group = sorted((r for r in rows if r["nfe"]==budget and r["arm"]==arm),
                               key=lambda r:(r["model"],r["seed"]))
                return np.array([r[metric] for r in group]).reshape(3,12)
            proposal = values("adaptive")
            for arm in ("adaptive","euler","calibrated_euler","ab2"):
                control = values(arm)
                result.append(dict(nfe=budget,metric=metric,arm=arm,mean=control.mean(),
                                   **interval(proposal-control)))
    return result


@torch.inference_mode()
def run(weights, prior, older_split, newer_split, out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    data,digest = images("t10k")
    excluded = set()
    for path in (older_split,newer_split):
        former = json.loads(path.read_text())
        assert former["data_sha256"]==digest
        excluded.update(i for batch in former["batches"] for i in batch["indices"])
    perm = torch.randperm(len(data),generator=torch.Generator().manual_seed(153000)).tolist()
    selected = [i for i in perm if i not in excluded][:16*96]
    assert len(selected)==len(set(selected))==16*96
    batches = [dict(seed=153100+i,indices=selected[96*i:96*(i+1)]) for i in range(16)]
    out.mkdir(parents=True,exist_ok=False)
    (out/"split.json").write_text(json.dumps(dict(data_sha256=digest,batches=batches,calibration_count=4),indent=2))
    models = list(load_models(weights,prior))
    local_rows = []
    for stage,groups in (("calibration",batches[:4]),("test",batches[4:])):
        rows = []
        for model_seed,model,calls in models:
            for batch in groups:
                seed = batch["seed"]
                target = data[batch["indices"]]
                initial = torch.randn(target.shape,generator=torch.Generator().manual_seed(seed))
                yy = kernel(target,target)
                for budget in BUDGETS:
                    if stage=="calibration":
                        arms = [("calibrated_euler",shift) for shift in SHIFTS]
                        arms += [("adaptive",strength) for strength in STRENGTHS]
                    else:
                        arms = [("euler",1.),("ab2",1.),*choices[budget]]
                        local_rows.extend(dict(model=model_seed,seed=seed,nfe=budget,**r)
                                          for r in diagnostics(model,initial,budget,calls))
                    for arm,parameter in arms:
                        calls.clear()
                        if arm=="adaptive":
                            output,lo,hi = adaptive(model,initial,budget,parameter)
                        else:
                            output = sample(model,initial,grid(budget,parameter),"ab2" if arm=="ab2" else "euler",seed)
                            lo,hi = 1.,1.
                        assert len(calls)==budget and torch.isfinite(output).all()
                        rows.append(dict(model=model_seed,seed=seed,nfe=budget,arm=arm,parameter=parameter,
                                         min_step_multiplier=lo,max_step_multiplier=hi,**score(output,target,yy)))
            print(stage,model_seed,round(time.perf_counter()-start,1),flush=True)
        if stage=="calibration":
            choices = {}
            for budget in BUDGETS:
                preferred = []
                for arm,params in (("calibrated_euler",SHIFTS),("adaptive",STRENGTHS)):
                    def loss(parameter):
                        scores = [r["clip"] for r in rows if r["nfe"]==budget and r["arm"]==arm
                                  and r["parameter"]==parameter]
                        assert len(scores)==12
                        return np.mean(scores)
                    preferred.append((arm,min(params,key=loss)))
                choices[budget] = preferred
            (out/"choices.json").write_text(json.dumps(choices,indent=2))
        save(out/f"{stage}.csv",rows)
    save(out/"summary.csv",summarize(rows))
    save(out/"defects.csv",local_rows)
    (out/"meta.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,torch=str(torch.__version__),
                                                  threads=2),indent=2))


@torch.inference_mode()
def replay_active(weights, prior, out):
    """Test the strongest nonzero rule from calibration even when zero won."""
    torch.set_num_threads(2)
    data,digest = images("t10k")
    config = json.loads((out/"split.json").read_text())
    assert config["data_sha256"]==digest
    with (out/"calibration.csv").open() as stream:
        calibration = list(csv.DictReader(stream))
    strengths = {}
    for budget in BUDGETS:
        def validation_score(strength):
            values = [float(r["clip"]) for r in calibration if int(r["nfe"])==budget
                      and r["arm"]=="adaptive" and float(r["parameter"])==strength]
            assert len(values)==12
            return np.mean(values)
        strengths[budget] = min((value for value in STRENGTHS if value>0),key=validation_score)
    (out/"active_choices.json").write_text(json.dumps(strengths,indent=2))
    rows = []
    for model_seed,model,calls in load_models(weights,prior):
        for batch in config["batches"][config["calibration_count"]:]:
            seed = batch["seed"]
            target = data[batch["indices"]]
            initial = torch.randn(target.shape,generator=torch.Generator().manual_seed(seed))
            yy = kernel(target,target)
            for budget,strength in strengths.items():
                calls.clear()
                output,lo,hi = adaptive(model,initial,budget,strength)
                assert len(calls)==budget and torch.isfinite(output).all()
                rows.append(dict(model=model_seed,seed=seed,nfe=budget,arm="active",parameter=strength,
                                 min_step_multiplier=lo,max_step_multiplier=hi,**score(output,target,yy)))
    save(out/"active_test.csv",rows)
    with (out/"test.csv").open() as stream:
        baseline = list(csv.DictReader(stream))
    comparisons = []
    for budget in BUDGETS:
        for metric in ("clip","raw"):
            active = np.array([r[metric] for r in rows if r["nfe"]==budget]).reshape(3,12)
            for arm in ("euler","calibrated_euler","ab2"):
                scores = np.array([float(r[metric]) for r in baseline if int(r["nfe"])==budget
                                   and r["arm"]==arm]).reshape(3,12)
                comparisons.append(dict(nfe=budget,metric=metric,arm=arm,active=active.mean(),
                                        baseline=scores.mean(),**interval(active-scores)))
    save(out/"active_summary.csv",comparisons)


def error_schedule(time_axis, curvature, budget, power):
    density = curvature**power
    area = np.r_[0.,np.cumsum(np.diff(time_axis)*(density[:-1]+density[1:])/2)]
    return tuple(np.interp(np.arange(budget)/budget,area/area[-1],time_axis))


@torch.inference_mode()
def replay_error_grid(weights, prior, out):
    """Allocate query points using the calibrated temporal error profile."""
    torch.set_num_threads(2)
    data,digest = images("t10k")
    config = json.loads((out/"split.json").read_text())
    assert config["data_sha256"]==digest
    cal,test = config["batches"][:4],config["batches"][4:]
    models = list(load_models(weights,prior))
    profile = []
    for _,model,calls in models:
        for batch in cal:
            state = torch.randn((len(batch["indices"]),784),
                                generator=torch.Generator().manual_seed(batch["seed"]))
            curvature = []
            previous = None
            calls.clear()
            for i in range(64):
                t = i/64
                endpoint = predict(model,state,t)
                velocity = (endpoint-state)/(1-t)
                if previous is not None:
                    curvature.append(float((64*rms(velocity-previous)).mean()))
                state = advance(state,endpoint,t,(i+1)/64)
                previous = velocity
            assert len(calls)==64
            profile.append([curvature[0],*curvature,curvature[-1]])
    curve = np.mean(profile,axis=0)
    time_axis = np.arange(65)/64
    save(out/"error_profile.csv",[dict(time=t,curvature=c) for t,c in zip(time_axis,curve)])
    powers = (0., .25, .5)

    rows = []
    for split,groups in (("calibration",cal),("test",test)):
        if split=="test":
            selected = {}
            for budget in BUDGETS:
                def loss(power):
                    return np.mean([r["clip"] for r in rows if r["nfe"]==budget and r["power"]==power])
                selected[budget] = min(powers,key=loss)
            (out/"error_grid_choices.json").write_text(json.dumps(selected,indent=2))
        for model_seed,model,calls in models:
            for batch in groups:
                seed = batch["seed"]
                target = data[batch["indices"]]
                initial = torch.randn(target.shape,generator=torch.Generator().manual_seed(seed))
                yy = kernel(target,target)
                for budget in BUDGETS:
                    for power in powers if split=="calibration" else (selected[budget],):
                        calls.clear()
                        times = error_schedule(time_axis,curve,budget,power)
                        output = sample(model,initial,times,"euler",seed)
                        assert len(calls)==budget
                        rows.append(dict(split=split,model=model_seed,seed=seed,nfe=budget,power=power,
                                         **score(output,target,yy)))
    save(out/"error_grid.csv",rows)
    with (out/"test.csv").open() as stream:
        baseline = list(csv.DictReader(stream))
    result = []
    for budget in BUDGETS:
        for metric in ("clip","raw"):
            observed = np.array([r[metric] for r in rows if r["nfe"]==budget and r["split"]=="test"]).reshape(3,12)
            for arm in ("euler","calibrated_euler","ab2"):
                reference = np.array([float(r[metric]) for r in baseline if int(r["nfe"])==budget
                                      and r["arm"]==arm]).reshape(3,12)
                result.append(dict(nfe=budget,metric=metric,arm=arm,power=selected[budget],value=observed.mean(),
                                   baseline=reference.mean(),**interval(observed-reference)))
    save(out/"error_grid_summary.csv",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","prior","older_split","newer_split","out"):
        parser.add_argument(name,type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--active-only",action="store_true")
    mode.add_argument("--error-grid-only",action="store_true")
    args = parser.parse_args()
    if not (args.active_only or args.error_grid_only):
        run(args.weights,args.prior,args.older_split,args.newer_split,args.out)
    if not args.error_grid_only:
        replay_active(args.weights,args.prior,args.out)
    if not args.active_only:
        replay_error_grid(args.weights,args.prior,args.out)
