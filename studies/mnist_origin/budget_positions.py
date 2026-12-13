"""Choose one next position after a common prefix and audit endpoint-space AB2."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from calibrate_euler_grid import SHIFTS, grid
from evaluate import sample
from time_branches import ANCHORS, BUDGETS, advance, images, interval, kernel, load_models, predict, save, score, torch


FRACTIONS = (-.5, -.25, -.125, 0., .125, .25, .375, .5, .6)
LATER = {1: (), 3: (.625, .8125)}


def candidates(anchor):
    return tuple(f for f in FRACTIONS if anchor + f * (1-anchor) >= 0)


def prefix(model, initial, anchor):
    state = initial
    previous = None
    for i in range(int(8*anchor)):
        t = i/8
        y = predict(model, state, t)
        previous = (y-state)/(1-t)
        state = advance(state,y,t,t+.125)
    return state, previous


def endpoint_ab2(state, endpoint, t, h, previous, previous_step, cap=None):
    """Transport the last velocity into the current endpoint coordinates."""
    velocity = (endpoint-state)/(1-t)
    if previous is None:
        return endpoint,velocity,0.
    coefficient = h/(2*previous_step)
    if cap is not None:
        coefficient = min(coefficient,cap)
    previous_endpoint = state+(1-t)*previous
    adjusted = endpoint+coefficient*(endpoint-previous_endpoint)
    direct = state+(1-t)*(velocity+coefficient*(velocity-previous))
    torch.testing.assert_close(adjusted,direct,atol=2e-5,rtol=2e-5)
    return adjusted,velocity,float((adjusted-direct).abs().max())


def finish(model, state, current, suffix, previous, use_ab2, cap=None):
    timeline = (current,*suffix)
    last_step = .125
    peak = 0.
    for t,s in zip(timeline,(*timeline[1:],1.)):
        y = predict(model,state,t)
        if use_ab2:
            y,previous,error = endpoint_ab2(state,y,t,s-t,previous,last_step,cap)
            peak = max(peak,error)
        if s == 1.:
            return y,peak
        state = advance(state,y,t,s)
        last_step = s-t


def choose(rows):
    choices = {}
    for a in ANCHORS:
        moves = candidates(a)
        monotonic = tuple(f for f in moves if f >= 0.)
        positive = tuple(f for f in moves if f > 0.)
        def find(pool, source, budgets):
            def mean(fraction):
                scores = [r["clip"] for r in rows if r["anchor"]==a and r["budget"] in budgets
                          and r["arm"]==source and r["parameter"]==fraction]
                assert len(scores)==len(budgets)*12
                return np.mean(scores)
            return min(pool,key=mean)
        common = find(monotonic,"candidate",BUDGETS)
        common_free = find(moves,"candidate",BUDGETS)
        ab2_common = find(positive,"ab2_candidate",BUDGETS)
        for b in BUDGETS:
            choices[a,b] = dict(shared=common, shared_bounded=common_free,
                                by_budget=find(monotonic,"candidate",(b,)),
                                bounded=find(moves,"candidate",(b,)),
                                ab2_shared=ab2_common,
                                ab2_selected=find(positive,"ab2_candidate",(b,)),
                                calibrated_euler=find(SHIFTS,"shift_candidate",(b,)))
    return choices


def summarize(rows):
    comparisons = (
        ("by_budget","shared"),("bounded","shared_bounded"),("bounded","by_budget"),
        ("by_budget","prefix_euler"),("by_budget","calibrated_euler"),("by_budget","ab2"),
        ("by_budget","fixed_tail_euler"),("ab2_selected","fixed_tail_ab2"),
        ("ab2_selected","ab2_shared"),("ab2_selected","prefix_ab2"),
        ("ab2_selected","ab2"),("ab2_selected","by_budget"),
    )
    summary = []
    for (anchor,budget) in [(a,b) for a in ANCHORS for b in BUDGETS]:
        subset = [r for r in rows if (r["anchor"],r["budget"])==(anchor,budget)]
        for metric in ("clip","raw"):
            def values(arm):
                group = sorted((r for r in subset if r["arm"]==arm), key=lambda r:(r["model"],r["seed"]))
                return np.array([r[metric] for r in group]).reshape(3,12)
            for arm,control in comparisons:
                x,y = values(arm),values(control)
                for label,index in [*( (m,[i]) for i,m in enumerate(sorted({r["model"] for r in subset}))),
                                    ("mean",[0,1,2])]:
                    summary.append(dict(anchor=anchor,budget=budget,metric=metric,model=label,arm=arm,
                                        control=control,value=x[index].mean(),baseline=y[index].mean(),
                                        **interval(x[index]-y[index])))
    return summary


@torch.inference_mode()
def run(weights, prior, previous, out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    data,digest = images("t10k")
    former = json.loads((previous/"split.json").read_text())
    assert former["data_sha256"] == digest
    excluded = {i for batch in former["batches"] for i in batch["indices"]}
    excluded.update(torch.randperm(len(data),generator=torch.Generator().manual_seed(147000))[:3072].tolist())
    perm = torch.randperm(len(data),generator=torch.Generator().manual_seed(152000)).tolist()
    selected = [i for i in perm if i not in excluded][:16*96]
    assert len(selected)==len(set(selected))==16*96
    batches = [dict(seed=152100+i,indices=selected[96*i:96*(i+1)]) for i in range(16)]
    out.mkdir(parents=True,exist_ok=False)
    (out/"split.json").write_text(json.dumps(dict(data_sha256=digest,batches=batches,
                                                  calibration_count=4),indent=2))
    models = list(load_models(weights,prior))
    for stage, groups in (("calibration",batches[:4]),("test",batches[4:])):
        rows = []
        for model_seed, model, calls in models:
            for batch in groups:
                seed = batch["seed"]
                target = data[batch["indices"]]
                init = torch.randn(target.shape,generator=torch.Generator().manual_seed(seed))
                yy = kernel(target,target)
                for current in ANCHORS:
                    for budget in BUDGETS:
                        total = int(8*current)+1+budget
                        if stage=="calibration":
                            arms = [("candidate",f) for f in candidates(current)]
                            arms += [("ab2_candidate",f) for f in candidates(current) if f>0]
                            arms += [("shift_candidate",shift) for shift in SHIFTS]
                        else:
                            arms = list(choices[current,budget].items())
                            arms += [(name,1.) for name in ("euler","ab2","prefix_euler","prefix_ab2")]
                            arms += [(name,1/(budget+1)) for name in ("fixed_tail_euler","fixed_tail_ab2")]
                        for arm,parameter in arms:
                            calls.clear()
                            error = 0.
                            if arm in ("euler","ab2","shift_candidate","calibrated_euler"):
                                schedule = grid(total,parameter)
                                output = sample(model,init,schedule,"ab2" if arm=="ab2" else "euler",seed)
                                if arm=="ab2":
                                    replay_calls = calls.copy()
                                    calls.clear()
                                    aux,error = finish(model,init,0.,schedule[1:],None,True)
                                    torch.testing.assert_close(aux,output,atol=2e-5,rtol=2e-5)
                                    assert len(calls)==len(replay_calls)
                            else:
                                state,prev = prefix(model,init,current)
                                if arm in ("prefix_euler","prefix_ab2"):
                                    fractions = tuple(i/(budget+1) for i in range(1,budget+1))
                                else:
                                    fractions = (parameter,*LATER[budget])
                                tail = tuple(current+f*(1-current) for f in fractions)
                                use_ab2 = arm in ("ab2_candidate","prefix_ab2","fixed_tail_ab2","ab2_shared","ab2_selected")
                                output,error = finish(model,state,current,tail,prev,use_ab2)
                                schedule = (*(i/8 for i in range(int(8*current))),current,*tail)
                            assert len(calls)==total and np.allclose(calls,schedule,atol=1e-7,rtol=0)
                            assert torch.isfinite(output).all()
                            rows.append(dict(model=model_seed,seed=seed,anchor=current,budget=budget,nfe=len(calls),
                                             arm=arm,parameter=parameter,first_s=schedule[int(8*current)+1],
                                             ab2_equivalence_error=error,**score(output,target,yy)))
        save(out/f"{stage}.csv",rows)
        if stage=="calibration":
            choices = choose(rows)
            (out/"choices.json").write_text(json.dumps([dict(anchor=a,budget=b,**r)
                                                       for (a,b),r in choices.items()],indent=2))
    save(out/"summary.csv",summarize(rows))
    cap_sensitivity(models, data, batches[4:], choices, out)
    (out/"meta.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,torch=str(torch.__version__),
                                                  threads=2),indent=2))


def cap_sensitivity(models, data, groups, choices, out):
    """Replay the early locked AB2 choices with a coefficient ceiling."""
    rows = []
    current = .25
    for model_seed,model,calls in models:
        for batch in groups:
            seed = batch["seed"]
            target = data[batch["indices"]]
            ref_kernel = kernel(target,target)
            initial = torch.randn(target.shape,generator=torch.Generator().manual_seed(seed))
            for budget in BUDGETS:
                selected = choices[current,budget]["ab2_selected"]
                for arm,first_fraction in (("selected",selected),("fixed_tail",1/(budget+1))):
                    tail = tuple(current+f*(1-current) for f in (first_fraction,*LATER[budget]))
                    calls.clear()
                    state,previous = prefix(model,initial,current)
                    output,_ = finish(model,state,current,tail,previous,True,1.5)
                    assert len(calls)==3+budget
                    rows.append(dict(model=model_seed,seed=seed,budget=budget,arm=arm,
                                     coefficient_cap=1.5,nfe=len(calls),**score(output,target,ref_kernel)))
    save(out/"cap_sensitivity.csv",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","prior","previous","out"):
        parser.add_argument(name,type=Path)
    config = parser.parse_args()
    run(config.weights,config.prior,config.previous,config.out)
