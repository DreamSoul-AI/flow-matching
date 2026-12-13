"""Test whether an optional probe earns its call cost over a fixed time grid."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bayesian_probe import file_rows, finish, make_batches, split_data, suffix
from calibrate_euler_grid import grid
from evaluate import sample
from long_step_defect import BUDGETS, error_schedule, rms
from time_branches import advance, images, interval, load_models, predict, save, score, torch


JUMPS = {1: .075, 2: .24}
ARMS = {"no_probe":0, "always_short":1, "always_far":2, "bayes":None}


def bayesian_fit(features, response):
    """Gaussian regression with a centered Gaussian prior on standardized slopes."""
    center = features.mean(0)
    scale = features.std(0).clip(1e-5)
    design = np.column_stack((np.ones(len(features)),(features-center)/scale))
    penalty = np.diag([1e-6,*([24.] * features.shape[1])])
    covariance = np.linalg.inv(design.T@design+penalty)
    mean = covariance@design.T@response
    residual = response-design@mean
    variance = (residual**2).sum(0)/(len(features)-design.shape[1])
    return center,scale,mean,covariance,variance


def posterior(features, fit):
    center,scale,mean,covariance,variance = fit
    design = np.column_stack((np.ones(len(features)),np.clip((features-center)/scale,-4.,4.)))
    leverage = ((design@covariance)*design).sum(1)
    return design@mean,np.sqrt(leverage[:,None]*variance)


def matrix(x,y):
    d = torch.cdist(x.clamp(-1,1),y.clamp(-1,1)).square()/784
    return sum(torch.exp(-d/(2*s*s)) for s in (.25,.5,1.,2.))/4


def replacement_loss(alt,base,target):
    """Exact change in empirical V-MMD² from replacing just one sample."""
    cross = matrix(alt,base)-matrix(base,base)
    cross.fill_diagonal_(0.)
    target_difference = matrix(alt,target)-matrix(base,target)
    return ((2000/len(base))*(cross-target_difference).sum(1)).numpy()


def prefix(model,initial,grid_prefix):
    x = initial
    previous = None
    for t,s in zip(grid_prefix[:-1],grid_prefix[1:]):
        y = predict(model,x,t)
        previous = (y-x)/(1-t)
        previous_t = t
        x = advance(x,y,t,s)
    t = grid_prefix[-1]
    y = predict(model,x,t)
    v = (y-x)/(1-t)
    features = np.log(np.column_stack((rms(x).numpy(),rms(y).numpy(),rms(v).numpy(),
                                       rms(v-previous).numpy()/(t-previous_t)))+1e-6)
    return x,y,features


def observed_features(x,y,probe_x,probe_y,current,probe_time,features):
    v = (y-x)/(1-current)
    per_sample_time = np.asarray(probe_time).reshape(-1)
    divisor = (1-float(probe_time) if np.isscalar(probe_time)
               else 1-probe_x.new_tensor(per_sample_time)[:,None])
    vp = (probe_y-probe_x)/divisor
    scale = np.maximum(np.abs(per_sample_time-current),1e-6)
    observed = np.log(np.column_stack((rms(vp).numpy(),rms(vp-v).numpy()/scale,
                                        rms(probe_y-y).numpy()/scale))+1e-6)
    return np.column_stack((features,observed))


def continuation(t,count,axis,area):
    return suffix(t,count+1,axis,area)[...,1:]


def plan(curve,axis,budget):
    timeline = error_schedule(axis,curve,budget,.5)
    anchor_index = min(range(1,budget-4),key=lambda i:abs(timeline[i]-.25))
    return timeline[:anchor_index+1],np.array(timeline[anchor_index+1:])


def collect(models,data,batches,axis,curve,area):
    records = {budget:[] for budget in BUDGETS}
    scores = []
    for model_seed,model,calls in models:
        for batch in batches:
            target,initial,yy = split_data(data,batch)
            for budget in BUDGETS:
                before,after = plan(curve,axis,budget)
                t,count = before[-1],len(after)
                calls.clear()
                x,y,features = prefix(model,initial,before)
                assert len(calls)==len(before)
                calls.clear()
                base = finish(model,x,y,t,after)
                assert len(calls)+len(before)==budget
                record = dict(seed=batch["seed"],features=features)
                scores.append(dict(model=model_seed,seed=batch["seed"],nfe=budget,action=0,accept=0,
                                   **score(base,target,yy)))
                for action,jump in JUMPS.items():
                    s = t+jump
                    calls.clear()
                    xp = advance(x,y,t,s)
                    yp = predict(model,xp,s)
                    assert len(calls)==1
                    post_features = observed_features(x,y,xp,yp,t,s,features)
                    losses = []
                    for accept in (0,1):
                        calls.clear()
                        start = s if accept else t
                        tail = continuation(start,count-1,axis,area)
                        new = finish(model,xp if accept else x,yp if accept else y,start,tail)
                        assert len(calls)+len(before)+1==budget
                        losses.append(replacement_loss(new,base,target))
                        scores.append(dict(model=model_seed,seed=batch["seed"],nfe=budget,action=action,
                                           accept=accept,**score(new,target,yy)))
                    record[action] = (post_features,np.column_stack(losses))
                records[budget].append(record)
        print("calibration",model_seed,flush=True)
    return records,scores


def fit_post(records,action):
    return bayesian_fit(np.concatenate([r[action][0] for r in records]),
                        np.concatenate([r[action][1] for r in records]))


def learn_value(records):
    """Form pre-probe labels using out-of-fold post-probe choices."""
    folds = {seed:{action:fit_post([r for r in records if r["seed"]!=seed],action) for action in JUMPS}
             for seed in sorted({r["seed"] for r in records})}
    x,y = [],[]
    for row in records:
        options = []
        for action in JUMPS:
            observed,losses = row[action]
            mean,_ = posterior(observed,folds[row["seed"]][action])
            options.append(losses[np.arange(len(observed)),mean.argmin(1)])
        x.append(row["features"])
        y.append(np.column_stack(options))
    return bayesian_fit(np.concatenate(x),np.concatenate(y)),{action:fit_post(records,action) for action in JUMPS}


def choose(features,pre,confidence=1.):
    mean,uncertainty = posterior(features,pre)
    # Zero is the loss of continuing on the fixed grid. Probe only when favorable.
    return np.column_stack((np.zeros(len(features)),mean+confidence*uncertainty)).argmin(1)


def replay_chain(model,calls,initial,before,after,axis,area,policies,action,confidence=1.):
    x,y,features = prefix(model,initial,before)
    t = before[-1]
    if action is None:
        selected = choose(features,policies[0],confidence)
    else:
        selected = np.full(len(initial),action)
    next_t = np.choose(selected,[after[0],t+JUMPS[1],t+JUMPS[2]])
    first = initial.new_tensor(next_t)[:,None]
    trial = advance(x,y,t,first)
    response = model(trial,first)
    observed = observed_features(x,y,trial,response,t,next_t,features)
    accepted = selected==0
    for key in JUMPS:
        mask = selected==key
        if mask.any():
            prediction,_ = posterior(observed[mask],policies[1][key])
            accepted[mask] = prediction.argmin(1)==1
    stays = torch.from_numpy(accepted)[:,None]
    state,endpoint = torch.where(stays,trial,x),torch.where(stays,response,y)
    start = np.where(accepted,next_t,t)
    tails = continuation(start,len(after)-1,axis,area)
    tails[selected==0] = after[1:]
    output = finish(model,state,endpoint,initial.new_tensor(start)[:,None],tails)
    assert len(calls)==len(before)+len(after) and torch.isfinite(output).all()
    assert np.allclose(calls,[*before,next_t[0],*tails[0]],atol=1e-7,rtol=0)
    return output,selected,accepted,next_t,tails


def evaluate(models,data,batches,axis,curve,area,estimates,mean_only=False):
    rows,routes,assignments = [],{},[]
    for model_seed,model,calls in models:
        for batch in batches:
            seed = batch["seed"]
            target,initial,yy = split_data(data,batch)
            for budget in BUDGETS:
                before,after = plan(curve,axis,budget)
                arms = {"bayes_mean":None} if mean_only else ARMS
                for arm,action in arms.items():
                    calls.clear()
                    start = time.perf_counter()
                    output,selected,accepted,next_t,tails = replay_chain(
                        model,calls,initial,before,after,axis,area,estimates[budget],action,
                        confidence=0. if mean_only else 1.)
                    elapsed = time.perf_counter()-start
                    rows.append(dict(model=model_seed,seed=seed,nfe=budget,arm=arm,seconds=elapsed,
                                     none=float((selected==0).mean()),short=float((selected==1).mean()),
                                     far=float((selected==2).mean()),restore=float((~accepted).mean()),
                                     **score(output,target,yy)))
                    for i,(action_i,accept_i) in enumerate(zip(selected,accepted)):
                        key = f"{budget}_{action_i}_{int(accept_i)}"
                        timeline = (*before,next_t[i],*tails[i])
                        assert len(timeline)==budget
                        entry = dict(route=key,nfe=budget,action=int(action_i),accepted=int(accept_i),
                                     times=" ".join(str(t) for t in timeline))
                        assert routes.setdefault(key,entry)==entry
                        assignments.append(dict(model=model_seed,seed=seed,sample=i,nfe=budget,arm=arm,route=key))
                if mean_only:
                    continue
                calls.clear()
                start = time.perf_counter()
                comparator = sample(model,initial,grid(budget,1.),"ab2",seed)
                assert len(calls)==budget
                rows.append(dict(model=model_seed,seed=seed,nfe=budget,arm="ab2",
                                 seconds=time.perf_counter()-start,none=1.,short=0.,far=0.,restore=0.,
                                 **score(comparator,target,yy)))
        print("test",model_seed,flush=True)
    return rows,assignments,list(routes.values())


def summarize(rows):
    result = []
    for budget in BUDGETS:
        for metric in ("clip","raw"):
            def values(arm):
                return np.array([r[metric] for r in rows if r["nfe"]==budget and r["arm"]==arm]).reshape(3,12)
            bayes = values("bayes")
            for arm in (*ARMS,"ab2"):
                matching = [r for r in rows if r["nfe"]==budget and r["arm"]==arm]
                result.append(dict(nfe=budget,metric=metric,arm=arm,mean=values(arm).mean(),
                                   **{k:np.mean([r[k] for r in matching])
                                      for k in ("none","short","far","restore","seconds")},
                                   **interval(bayes-values(arm))))
    return result


@torch.inference_mode()
def run(weights,prior,evidence,previous,out,resume_test=False,mean_only=False):
    start = time.perf_counter()
    torch.set_num_threads(2)
    data,digest = images("t10k")
    profile = file_rows(evidence/"error_profile.csv")
    axis,curve = [np.array([float(r[k]) for r in profile]) for k in ("time","curvature")]
    density = np.sqrt(curve)
    area = np.r_[0.,np.cumsum(np.diff(axis)*(density[:-1]+density[1:])/2)]
    area /= area[-1]
    excluded = set()
    for folder in (evidence,previous):
        split = json.loads((folder/"split.json").read_text())
        assert split["data_sha256"]==digest
        excluded.update(i for group in split["batches"] for i in group["indices"])
    models = list(load_models(weights,prior))
    if resume_test or mean_only:
        config = json.loads((out/"split.json").read_text())
        assert config["data_sha256"]==digest and config["calibration_count"]==4
        batches = config["batches"]
        frozen = json.loads((out/"posterior.json").read_text())
        estimates = {int(b): (tuple(np.asarray(a) for a in f["before"]),
                             {int(k):tuple(np.asarray(a) for a in fit) for k,fit in f["after"].items()})
                     for b,f in frozen.items()}
    else:
        batches = make_batches(data,excluded,shuffle_seed=155000,first_seed=155100)
        out.mkdir(parents=True,exist_ok=False)
        (out/"split.json").write_text(json.dumps(dict(data_sha256=digest,batches=batches,calibration_count=4),indent=2))
        records,calibration = collect(models,data,batches[:4],axis,curve,area)
        estimates = {budget:learn_value(records[budget]) for budget in BUDGETS}
        frozen = {budget:dict(before=[a.tolist() for a in pre],
                              after={action:[a.tolist() for a in fit] for action,fit in post.items()})
                  for budget,(pre,post) in estimates.items()}
        (out/"posterior.json").write_text(json.dumps(frozen,indent=2))
        save(out/"calibration.csv",calibration)
    test_start = time.perf_counter()
    rows,paths,routes = evaluate(models,data,batches[4:],axis,curve,area,estimates,mean_only)
    if mean_only:
        reference = file_rows(out/"test.csv")
        sensitivity = []
        for budget in BUDGETS:
            group = [r for r in rows if r["nfe"]==budget]
            control = [r for r in reference if int(r["nfe"])==budget and r["arm"]=="no_probe"]
            for metric in ("clip","raw"):
                a = np.array([r[metric] for r in group]).reshape(3,12)
                b = np.array([float(r[metric]) for r in control]).reshape(3,12)
                sensitivity.append(dict(nfe=budget,metric=metric,mean=a.mean(),baseline=b.mean(),
                                        **{k:np.mean([r[k] for r in group]) for k in ("none","short","far","restore")},
                                        **interval(a-b)))
        for name,data_rows in (("test",rows),("paths",paths),("routes",routes),("summary",sensitivity)):
            save(out/f"mean_only_{name}.csv",data_rows)
        return
    for name,output in (("test",rows),("paths",paths),("routes",routes),("summary",summarize(rows))):
        save(out/f"{name}.csv",output)
    (out/"timing.json").write_text(json.dumps(dict(calibration=None if resume_test else test_start-start,
                                                    test=time.perf_counter()-test_start,
                                                    torch=str(torch.__version__),threads=2),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","prior","evidence","previous","out"):
        parser.add_argument(name,type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume-test",action="store_true")
    mode.add_argument("--mean-only",action="store_true")
    args=parser.parse_args()
    run(args.weights,args.prior,args.evidence,args.previous,args.out,args.resume_test,args.mean_only)
