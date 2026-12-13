"""Calibrate a Bayesian next-query rule after a wide jump on frozen MNIST models."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from calibrate_euler_grid import grid
from evaluate import sample
from long_step_defect import BUDGETS, error_schedule, rms
from time_branches import advance, images, interval, kernel, load_models, predict, save, score, torch


ANCHOR = .25
PROBES = (.50,.70)
ACTIONS = np.array([-.5,-.25,.125,.35])
POLICIES = dict(bayes_free=np.arange(4), bayes_forward=np.array([2,3]),
                bayes_return=np.array([0,1]), prior_only=np.arange(4))


def file_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def suffix(start,count,axis,area):
    start = np.asarray(start)
    from_mass = np.interp(start,axis,area)[...,None]
    masses = from_mass+(1-from_mass)*np.arange(count)/count
    times = np.interp(masses,area,axis)
    times[...,0] = start
    return times


def from_prefix(model,initial,budget):
    x = initial
    steps = budget//8
    for i in range(steps):
        t = ANCHOR*i/steps
        x = advance(x,predict(model,x,t),t,ANCHOR*(i+1)/steps)
    return x,predict(model,x,ANCHOR)


def observe(model,initial,budget,probe):
    x,y = from_prefix(model,initial,budget)
    xp = advance(x,y,ANCHOR,probe)
    yp = predict(model,xp,probe)
    velocity = (y-x)/(1-ANCHOR)
    observed = (yp-xp)/(1-probe)
    features = np.log(np.stack((rms(velocity).numpy(),rms(observed).numpy(),
                                rms(observed-velocity).numpy()/(probe-ANCHOR),
                                rms(yp).numpy()),axis=1)+1e-5)
    return xp,yp,features


def finish(model,state,endpoint,probe,times):
    current = probe if torch.is_tensor(probe) else state.new_full((len(state),1),probe)
    for j in range(times.shape[-1]):
        values = np.broadcast_to(times[...,j], (len(state),)).copy()
        next_t = torch.from_numpy(values).to(state.dtype)[:,None]
        state = advance(state,endpoint,current,next_t)
        endpoint = model(state,next_t)
        current = next_t
    return endpoint


def kernel_vector(x,y):
    d = torch.cdist(x.clamp(-1,1),y.clamp(-1,1)).square()/784
    return sum(torch.exp(-d/(2*s*s)).mean(1) for s in (.25,.5,1.,2.))/4


def fit(records):
    features = np.concatenate([row["features"] for row in records])
    targets = np.concatenate([row["potential"] for row in records])
    center = features.mean(0)
    scale = features.std(0).clip(1e-4)
    design = np.column_stack((np.ones(len(features)),(features-center)/scale))
    penalty = np.diag([1e-6,24.,24.,24.,24.])
    covariance = np.linalg.inv(design.T@design+penalty)
    coefficients = covariance@design.T@targets
    residual = targets-design@coefficients
    variance = residual.var(0,ddof=design.shape[1]).clip(1e-8)
    factor = np.linalg.cholesky(covariance)
    return center,scale,coefficients,variance,factor


def decide(features,post,arm,seed):
    center,scale,mean,variance,factor = post
    normalized = np.clip((features-center)/scale,-4.,4.)
    if arm=="prior_only":
        normalized = np.zeros_like(normalized)
    design = np.column_stack((np.ones(len(features)),normalized))
    rng = np.random.default_rng(880000+seed)
    draws = rng.standard_normal((len(features),len(mean),len(ACTIONS)))
    deviation = np.einsum("ij,njk->nik",factor,draws)*np.sqrt(variance)
    loss = np.einsum("ni,nik->nk",design,mean+deviation)
    candidates = POLICIES[arm]
    return candidates[loss[:,candidates].argmin(1)]


def choose_probes(records):
    chosen = {}
    diagnostics = []
    for budget in BUDGETS:
        losses = {}
        for probe in PROBES:
            group = records[budget,probe]
            scores = []
            for seed in sorted({r["seed"] for r in group}):
                post = fit([r for r in group if r["seed"]!=seed])
                for batch in (r for r in group if r["seed"]==seed):
                    picks = decide(batch["features"],post,"bayes_free",seed)
                    indices = torch.as_tensor(picks)
                    selected = batch["outputs"][indices,torch.arange(len(picks))]
                    scores.append(score(selected,batch["target"],batch["yy"])["clip"])
            losses[probe] = np.mean(scores)
            diagnostics.append(dict(nfe=budget,probe=probe,calibration_clip=losses[probe]))
        chosen[budget] = min(losses,key=losses.get)
    return chosen,diagnostics


def make_batches(data,excluded,shuffle_seed=154000,first_seed=154100):
    order = torch.randperm(len(data),generator=torch.Generator().manual_seed(shuffle_seed)).tolist()
    selected = [i for i in order if i not in excluded][:16*96]
    assert len(selected)==len(set(selected))==16*96
    return [dict(seed=first_seed+i,indices=selected[96*i:96*(i+1)]) for i in range(16)]


def split_data(data,batch):
    target = data[batch["indices"]]
    initial = torch.randn(target.shape,generator=torch.Generator().manual_seed(batch["seed"]))
    return target,initial,kernel(target,target)


def collect(models,data,batches,axis,curve,area):
    records = {(budget,probe):[] for budget in BUDGETS for probe in PROBES}
    trace = []
    for model_seed,model,calls in models:
        for batch in batches:
            target,initial,yy = split_data(data,batch)
            for budget in BUDGETS:
                calls.clear()
                reference = sample(model,initial,error_schedule(axis,curve,budget,.5),"euler",batch["seed"])
                assert len(calls)==budget
                count = budget-(budget//8+2)
                for probe in PROBES:
                    calls.clear()
                    state,endpoint,features = observe(model,initial,budget,probe)
                    prefix_calls = len(calls)
                    outputs,potentials = [],[]
                    for fraction in ACTIONS:
                        first = probe+fraction*(1-probe)
                        tail = suffix(first,count,axis,area)
                        calls.clear()
                        x = finish(model,state,endpoint,probe,tail)
                        assert prefix_calls+len(calls)==budget and torch.isfinite(x).all()
                        potential = 2000*(kernel_vector(x,reference)-kernel_vector(x,target))
                        outputs.append(x)
                        potentials.append(potential.numpy())
                        trace.append(dict(nfe=budget,model=model_seed,seed=batch["seed"],probe=probe,
                                          first=first,**score(x,target,yy)))
                    records[budget,probe].append(dict(seed=batch["seed"],features=features,
                                                       potential=np.stack(potentials,axis=1),
                                                       outputs=torch.stack(outputs),target=target,yy=yy))
        print("calibration",model_seed,flush=True)
    return records,trace


def evaluate(models,data,batches,axis,curve,area,chosen,posts):
    rows,paths = [],[]
    for model_seed,model,calls in models:
        for batch in batches:
            seed = batch["seed"]
            target,initial,yy = split_data(data,batch)
            for budget in BUDGETS:
                for arm in ("fixed_error","uniform_euler","ab2"):
                    calls.clear()
                    times = error_schedule(axis,curve,budget,.5) if arm=="fixed_error" else grid(budget,1.)
                    x = sample(model,initial,times,"ab2" if arm=="ab2" else "euler",seed)
                    assert len(calls)==budget
                    rows.append(dict(model=model_seed,seed=seed,nfe=budget,arm=arm,return_rate=0.,
                                     action_changed_from_prior=0.,arm_probe=None,**score(x,target,yy)))
                probe = chosen[budget]
                calls.clear()
                state,endpoint,features = observe(model,initial,budget,probe)
                prefix_calls = len(calls)
                count = budget-prefix_calls
                prior_actions = decide(features,posts[budget],"prior_only",seed)
                for arm in POLICIES:
                    chosen_actions = decide(features,posts[budget],arm,seed)
                    first = probe+ACTIONS[chosen_actions]*(1-probe)
                    tail = suffix(first,count,axis,area)
                    calls.clear()
                    x = finish(model,state,endpoint,probe,tail)
                    assert prefix_calls+len(calls)==budget and torch.isfinite(x).all()
                    assert np.allclose(calls,tail[0],atol=1e-7,rtol=0)
                    rows.append(dict(model=model_seed,seed=seed,nfe=budget,arm=arm,arm_probe=probe,
                                     return_rate=float((first<probe).mean()),
                                     action_changed_from_prior=float((chosen_actions!=prior_actions).mean()),
                                     **score(x,target,yy)))
                    for i in range(len(initial)):
                        prefix = ANCHOR*np.arange(budget//8+1)/(budget//8)
                        schedule = [*prefix,probe,*tail[i]]
                        assert len(schedule)==budget
                        paths.append(dict(model=model_seed,seed=seed,sample=i,nfe=budget,arm=arm,
                                          probe=probe,next_t=float(first[i]),times=" ".join(str(q) for q in schedule)))
        print("test",model_seed,flush=True)
    return rows,paths


def summarize(rows):
    summaries = []
    for budget in BUDGETS:
        for metric in ("clip","raw"):
            def values(arm):
                return np.array([r[metric] for r in rows if r["arm"]==arm and r["nfe"]==budget]).reshape(3,12)
            free = values("bayes_free")
            for arm in ("fixed_error","uniform_euler","ab2",*POLICIES):
                scores = values(arm)
                matching = [r for r in rows if r["arm"]==arm and r["nfe"]==budget]
                summaries.append(dict(nfe=budget,metric=metric,arm=arm,mean=scores.mean(),
                                      return_rate=np.mean([r["return_rate"] for r in matching]),
                                      changed=np.mean([r["action_changed_from_prior"] for r in matching]),
                                      **interval(free-scores)))
    return summaries


def save_paths(folder, paths):
    """Store one time sequence per possible route and one assignment per sample."""
    routes = {}
    assignments = []
    for path in paths:
        key = (path["nfe"],path["probe"],path["next_t"])
        row = dict(nfe=key[0],probe=key[1],next_t=key[2],times=path["times"])
        assert routes.setdefault(key,row)==row
        assignments.append({k:v for k,v in path.items() if k!="times"})
    save(folder/"paths.csv",assignments)
    save(folder/"routes.csv",list(routes.values()))


def per_model(rows):
    model_rows = []
    for budget in BUDGETS:
        for model in sorted({row["model"] for row in rows}):
            group = [row for row in rows if row["nfe"]==budget and row["model"]==model]
            for metric in ("clip","raw"):
                def scores(arm):
                    return np.array([row[metric] for row in group if row["arm"]==arm]).reshape(1,12)
                reference = scores("bayes_free")
                for arm in ("fixed_error","uniform_euler","ab2",*POLICIES):
                    control = scores(arm)
                    model_rows.append(dict(nfe=budget,model=model,metric=metric,arm=arm,mean=control.mean(),
                                           **interval(reference-control)))
    return model_rows


@torch.inference_mode()
def run(weights,prior,evidence,out):
    start = time.perf_counter()
    torch.set_num_threads(2)
    data,digest = images("t10k")
    profile = file_rows(evidence/"error_profile.csv")
    axis,curve = [np.array([float(r[k]) for r in profile]) for k in ("time","curvature")]
    density = np.sqrt(curve)
    area = np.r_[0.,np.cumsum(np.diff(axis)*(density[:-1]+density[1:])/2)]
    area /= area[-1]
    old = json.loads((evidence/"split.json").read_text())
    assert digest==old["data_sha256"]
    batches = make_batches(data,{i for b in old["batches"] for i in b["indices"]})
    out.mkdir(parents=True,exist_ok=False)
    (out/"split.json").write_text(json.dumps(dict(data_sha256=digest,batches=batches,calibration_count=4),indent=2))
    models = list(load_models(weights,prior))
    records,calibration = collect(models,data,batches[:4],axis,curve,area)
    chosen,diagnostics = choose_probes(records)
    posts = {budget:fit(records[budget,probe]) for budget,probe in chosen.items()}
    out_model = {b:dict(probe=chosen[b],posterior=[a.tolist() for a in p]) for b,p in posts.items()}
    (out/"posterior.json").write_text(json.dumps(out_model,indent=2))
    save(out/"calibration.csv",calibration)
    save(out/"probe_calibration.csv",diagnostics)
    before_test = time.perf_counter()
    rows,paths = evaluate(models,data,batches[4:],axis,curve,area,chosen,posts)
    save(out/"test.csv",rows)
    save_paths(out,paths)
    save(out/"summary.csv",summarize(rows))
    save(out/"by_model.csv",per_model(rows))
    (out/"timing.json").write_text(json.dumps(dict(calibration=before_test-start,
                                                   test=time.perf_counter()-before_test,
                                                   torch=str(torch.__version__),threads=2),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights","prior","evidence","out"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    run(args.weights,args.prior,args.evidence,args.out)
