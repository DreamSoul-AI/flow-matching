"""Plot measured query schedules and one paired trajectory from the 64-call study."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from long_step_defect import error_schedule, score
from evaluate import sample
from time_branches import images, kernel, load_models, save, torch


BUDGET = 64
COLORS = ("#245689", "#ae492d")
LABELS = ("均匀网格", "按误差分配")
SNAPSHOTS = np.array((0., .25, .5, .75, .875, .9375, 1.))


def plot_grid(uniform, weighted, out):
    fig, (ticks,steps) = plt.subplots(2,1,figsize=(9.5,5.5),height_ratios=(1,1.65),
                                     layout="constrained",sharex=True)
    fig.suptitle("同样 64 次调用，实际查询时间如何分布",fontsize=17,fontweight="bold")
    for ax in (ticks,steps):
        ax.axvspan(.875,1,color="#f6dfcc",alpha=.6,zorder=0)
        ax.set_xlim(0,1)
    for y,times,label,color in zip((1,0),(uniform,weighted),LABELS,COLORS):
        ticks.vlines(times,y-.22,y+.22,color=color,linewidth=1.15)
        n = sum(t>=.875 for t in times)
        ticks.text(.94,y+.31,f"最后 1/8：{n} 次",ha="center",color=color,fontsize=10)
        edges = (*times,1.)
        steps.stairs(np.diff(edges),edges,baseline=None,label=label,color=color,linewidth=2)
    ticks.set_yticks([0,1],LABELS[::-1])
    ticks.set_ylim(-.4,1.7)
    ticks.set_title("每一条短线是一次模型调用",loc="left",fontsize=11)
    steps.set_title("曲线越低，相邻调用越密",loc="left",fontsize=11)
    steps.set_yscale("log")
    steps.set_yticks([.003,.006,.012,.025,.05],["0.003","0.006","0.012","0.025","0.050"])
    steps.set_ylabel("步长 Δt（对数轴）")
    steps.set_xticks([0,.25,.5,.75,.875,1],["0","0.25","0.5","0.75","0.875","1"])
    steps.set_xlabel("实际时间 t　　0 为噪声 · 1 为最终输出")
    steps.grid(axis="y",alpha=.2)
    steps.legend(frameon=False,loc="upper right")
    for ax in (ticks,steps):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"time-grid-64.png",dpi=168)
    plt.close(fig)


@torch.inference_mode()
def trace(model, initial, schedule, seed):
    trajectory = []
    hook = model.register_forward_pre_hook(
        lambda _,args: trajectory.append(args[0][0].numpy().copy())
    )
    try:
        final = sample(model,initial,schedule,"euler",seed)
    finally:
        hook.remove()
    trajectory.append(final[0].numpy().copy())
    return np.stack(trajectory),final


def plot_path(paths, grids, out):
    fig = plt.figure(figsize=(10.4,4.8),layout="constrained")
    fig.suptitle("同一个噪声起点走出的两条 64 次轨迹",fontsize=16,fontweight="bold")
    spec = fig.add_gridspec(2,8,width_ratios=[2.8,*([1]*7)])
    projected = fig.add_subplot(spec[:,0])
    matrices = np.concatenate(paths).astype(float)
    center = matrices.mean(0)
    _,_,basis = np.linalg.svd(matrices-center,full_matrices=False)
    for i,(path,times,label,color) in enumerate(zip(paths,grids,LABELS,COLORS)):
        latent = (path-center) @ basis[:2].T
        projected.plot(*latent.T,color=color,label=label,linewidth=1.8)
        projected.scatter(*latent[[0,-1]].T,c=color,s=23)
        if i==0:
            projected.annotate("同一噪声起点",latent[0],xytext=(0,-16),textcoords="offset points",fontsize=9)
        for j,t in enumerate(SNAPSHOTS):
            ax = fig.add_subplot(spec[i,j+1])
            index = min(np.searchsorted(times,t,side="right")-1,len(times)-2)
            fraction = (t-times[index])/(times[index+1]-times[index])
            image = (1-fraction)*path[index]+fraction*path[index+1]
            ax.imshow(image.reshape(28,28).clip(-1,1),cmap="gray",vmin=-1,vmax=1,interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color(color)
                side.set_linewidth(1.3)
            ax.set_title(f"t={t:g}" if i==0 else "",fontsize=9)
    projected.legend(frameon=False,loc="best",fontsize=9)
    projected.set_title("784 维状态投影到二维",fontsize=10)
    projected.set_xticks([])
    projected.set_yticks([])
    projected.spines[["top","right","left","bottom"]].set_visible(False)
    fig.text(.53,.012,"右图在相同 t 处读出状态，按显示范围裁剪。每个小图不一定是一次实际调用。",
             ha="center",fontsize=9)
    fig.savefig(out/"trajectory-64.png",dpi=168)
    plt.close(fig)


def run(weights,prior,out,font):
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    torch.set_num_threads(2)
    with (out/"error_profile.csv").open() as stream:
        profile = list(csv.DictReader(stream))
    power = json.loads((out/"error_grid_choices.json").read_text())[str(BUDGET)]
    time_axis,curvature = [np.array([float(r[k]) for r in profile]) for k in ("time","curvature")]
    uniform,weighted = [error_schedule(time_axis,curvature,BUDGET,value) for value in (0.,power)]
    assert sum(t>=.875 for t in uniform)==8 and sum(t>=.875 for t in weighted)==29
    config = json.loads((out/"split.json").read_text())
    batch = config["batches"][config["calibration_count"]]
    model_seed,model,calls = next(load_models(weights,prior))
    initial = torch.randn((len(batch["indices"]),784),generator=torch.Generator().manual_seed(batch["seed"]))
    paths = []
    for schedule in (uniform,weighted):
        calls.clear()
        path,final = trace(model,initial,schedule,batch["seed"])
        assert len(calls)==BUDGET and np.allclose(calls,schedule,rtol=0,atol=1e-7)
        paths.append(path)
    data,digest = images("t10k")
    assert config["data_sha256"]==digest
    target = data[batch["indices"]]
    measured = score(final,target,kernel(target,target))
    with (out/"error_grid.csv").open() as stream:
        expected, = (r for r in csv.DictReader(stream) if r["split"]=="test"
                     and int(r["model"])==model_seed and int(r["nfe"])==BUDGET
                     and int(r["seed"])==batch["seed"])
    assert abs(measured["clip"]-float(expected["clip"]))<.0001, (measured,expected)
    plot_grid(uniform,weighted,out)
    times_path = out/"query_times_64.csv"
    rows = [dict(call=i+1,uniform=a,error_weighted=b) for i,(a,b) in enumerate(zip(uniform,weighted))]
    if times_path.exists():
        with times_path.open() as stream:
            actual = list(csv.DictReader(stream))
        assert actual == [{k:str(v) for k,v in r.items()} for r in rows]
    else:
        save(times_path,rows)
    plot_path(paths,[np.array((*t,1.)) for t in (uniform,weighted)],out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights","prior","out","font"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    run(args.weights,args.prior,args.out,args.font)
