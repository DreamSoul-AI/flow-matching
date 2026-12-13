"""Plot a paired 64-call trajectory in which the free policy returned."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def run(folder,font):
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    with (folder/"paths.csv").open() as f:
        paths = [r for r in csv.DictReader(f) if r["nfe"]=="64"]
    with (folder/"routes.csv").open() as f:
        routes = {(r["nfe"],r["probe"],r["next_t"]):np.fromstring(r["times"],sep=" ")
                  for r in csv.DictReader(f)}
    example = next(r for r in paths if r["arm"]=="bayes_free" and float(r["next_t"])<float(r["probe"]))
    paired = next(r for r in paths if r["arm"]=="bayes_forward"
                  and all(r[k]==example[k] for k in ("model","seed","sample")))
    x = np.arange(1,66)
    fig,(wide,detail) = plt.subplots(1,2,figsize=(11,4.2),layout="constrained",width_ratios=(1.25,1))
    fig.suptitle("同一张图，先远探再决定下一步",fontsize=16,fontweight="bold")
    for row,label,color in ((example,"允许回退","#b7502f"),(paired,"只许前进","#275a8c")):
        route = routes[row["nfe"],row["probe"],row["next_t"]]
        assert len(route)==64
        for ax in (wide,detail):
            ax.plot(x,[*route,1.],color=color,label=label,linewidth=2)
            ax.scatter(x[[8,9,10]],route[[8,9,10]],color=color,s=30,zorder=5)
    wide.set(xlim=(1,65),ylim=(0,1.03),xlabel="实际模型调用序号",ylabel="查询时间 t",
             title="完整 64 次轨迹")
    wide.set_xticks([1,10,20,30,40,50,60,65],["1","10","20","30","40","50","60","输出"])
    detail.set(xlim=(7,17),ylim=(.15,.85),xlabel="实际模型调用序号",ylabel="查询时间 t",
               title="远探附近放大")
    detail.annotate("第 10 次共同探到 0.50",(10,.5),xytext=(10.5,.234),
                    arrowprops=dict(arrowstyle="-",alpha=.7),fontsize=9)
    detail.annotate("第 11 次回到 "+f"{float(example['next_t']):.3f}",(11,float(example["next_t"])),
                    xytext=(12.8,.32),arrowprops=dict(arrowstyle="-",alpha=.7),fontsize=9,color="#b7502f")
    for ax in (wide,detail):
        ax.grid(alpha=.16)
        ax.spines[["top","right"]].set_visible(False)
    wide.legend(frameon=False,loc="lower right")
    fig.savefig(folder/"backtrack-64.png",dpi=160)
    plt.close(fig)
    print({k:example[k] for k in ("model","seed","sample","probe","next_t")},paired["next_t"])


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
