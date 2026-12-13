"""Create static evidence plots from Task 2.7 simulation outputs."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.task2_7_validate import OUT, read
from tools.task2_7_demand import SCENARIOS, K

PALETTE = ("#166675","#a25921","#73549b")


def save(fig,name):
    out = OUT/"figures"
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/f"{name}.png",dpi=155)
    plt.close(fig)


def baseline():
    with (OUT/"round_validation.csv").open(encoding="utf-8",newline="") as f:
        raw = list(csv.DictReader(f))
    arr = lambda field: np.array([float(x[field]) if x[field] else np.nan for x in raw])
    fig,ax = plt.subplots(4,1,figsize=(12,9),sharex=True,layout="constrained")
    for i,field,label in ((0,"native_throughput","Native"),(1,"observer_throughput","Observed")):
        ax[0].plot(arr(field),color=PALETTE[i],linestyle="-" if i==0 else "--",linewidth=1,label=label)
    ax[0].legend()
    ax[0].set_ylabel("Arena samples/s")
    ax[1].plot(arr("throughput_difference"),color=PALETTE[2],linewidth=1)
    ax[1].set_ylabel("Observed − native")
    for i,(field,label) in enumerate((("native_cumulative_mean_scheduling_s","Native"),
                                      ("full_cumulative_mean_scheduling_s","Observed"))):
        ax[2].plot(arr(field),color=PALETTE[i],linewidth=1.2,label=label)
    ax[2].legend()
    ax[2].set_ylabel("Mean scheduling wall time (s)")
    categories = ("stable_gpu_placement_equal","stable_running_set_equal","stable_completion_equal")
    offset = np.arange(3)
    for i,category in enumerate(categories):
        matches = np.array([x[category] == "True" for x in raw])
        ax[3].scatter(np.where(~matches)[0],np.repeat(i,np.count_nonzero(~matches)),color="#c2133c",s=7)
        ax[3].hlines(i,0,len(raw)-1,color="#cfd8e2",linewidth=1)
        if matches.all():
            ax[3].text(len(raw)*.02,i+.14,"0 differences",fontsize=8,color="#166675")
    ax[3].set_ylim(-.25,2.55)
    ax[3].set_yticks(offset,["GPU placement","Running jobs","Completed jobs"])
    ax[3].set_xlabel("Philly round")
    fig.suptitle("Arena throughput and consistency checks · derived")
    save(fig,"baseline_and_checks")


def sweep(rows):
    defs = [("ratio_active","Active node-round overload %"),("ratio_all","All node-round overload %"),
            ("affected_job_ratio","Unique affected jobs %"),("affected_job_round_ratio","Affected job-rounds %"),
            ("max_demand_supply","Maximum demand/supply"),("linear_mean_slowdown","Linear mean slowdown %")]
    fig,axes = plt.subplots(2,3,figsize=(13,7),sharex=True,layout="constrained")
    for ax,(f,name) in zip(axes.flat,defs):
        for i,a in enumerate(SCENARIOS):
            for rho,ls in ((.7,"-"),(.8,"--"),(.9,":")):
                sub=sorted((r for r in rows if r["scenario"]==a and r["rho"]==rho),key=lambda r:r["cpu_per_gpu"])
                ax.plot([r["cpu_per_gpu"] for r in sub],
                        [r[f]*(100 if "%" in name else 1) if r[f] is not None else np.nan for r in sub],
                        marker=(".","x","o")[i],color=PALETTE[i],linewidth=1.3,markersize=4,linestyle=ls,
                        label=f"{a[0]}, ρ={rho}")
        ax.set_title(name)
        if all(r[f] == 0 for r in rows):
            ax.set_ylim(-.025, .5)
            ax.set_yticks([0])
            ax.text(.5,.45,"0 across all settings",transform=ax.transAxes,ha="center",color="#454e59")
        ax.grid(alpha=.2)
        ax.set_xscale("log",base=2)
        ax.set_xticks(K,[str(x) for x in K])
    axes[0,0].legend(ncols=3,fontsize=7)
    fig.supxlabel("CPU cores per GPU")
    fig.suptitle("CPU supply sweep · derived / proxy / assumption")
    save(fig,"ratio_sweep")


def heatmap():
    with np.load(OUT/"severity_rho70_k1.npz",allow_pickle=False) as f:
        heat, types = f["heat"],f["gpu_types"]
    marks = [(np.where(types==g)[0],g.upper()) for g in dict.fromkeys(types)]
    fig,axes = plt.subplots(3,1,figsize=(12,8),sharex=True,layout="constrained")
    bound=max(float(heat.max()),.001)
    for i,ax in enumerate(axes):
        colors=ax.imshow(heat[i].T,aspect="auto",origin="lower",cmap="magma",vmin=0,
                         vmax=bound,interpolation="nearest")
        ax.set_yticks([float(x.mean()) for x,_ in marks],[g for _,g in marks])
        ax.set_ylabel("Node index")
        ax.set_title(SCENARIOS[i]+(" · all zero" if not heat[i].any() else ""))
    axes[-1].set_xlabel("Philly round")
    scale = fig.colorbar(colors,ax=axes,label="Positive demand excess / supply")
    if not heat.any():
        scale.set_ticks([0])
    fig.suptitle("Overload severity · 1 core/GPU, ρ=0.7 · derived / proxy / assumption")
    save(fig,"severity_heatmap")


def positive_bins(values):
    h={int(k):v for k,v in values.items() if k!="zero"}
    return sorted(h),[h[k] for k in sorted(h)]


def demand(e):
    fig,ax = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    caps=e["node_catalog_counts"]
    ax[0,0].bar(list(caps),list(caps.values()),color=PALETTE[0])
    ax[0,0].set_title("Official node topology"); ax[0,0].set_ylabel("Nodes")
    for i,a in enumerate(SCENARIOS):
        r=next(x for x in e["data"] if x["scenario"]==a and x["rho"]==.7 and x["cpu_per_gpu"]==1)
        ax[0,1].plot(*positive_bins(r["demand_supply_log2_counts"]),marker=".",color=PALETTE[i],label=a[0])
    ax[0,1].set_title("Positive demand/supply · K=1, ρ=0.7")
    ax[0,1].set_xlabel("Log2 interval floor"); ax[0,1].set_ylabel("Active node-rounds"); ax[0,1].legend()
    for j,a in enumerate(("A_independent","C_centralized")):
        axis=ax[1,j]
        for i,m in enumerate(("wide_resnet","bert","moe")):
            axis.plot(*positive_bins(e["model_demand_log2_counts"].get(f"{a}/{m}",{})),
                      marker=".",label=m,color=PALETTE[i])
        axis.set_title(f"{a[0]} · positive CPU demand by model")
        axis.set_xlabel("Log2 core equivalents, interval floor"); axis.set_ylabel("Job-node-rounds"); axis.legend()
    fig.suptitle("Demand distributions · derived / proxy / assumption")
    save(fig,"demand_distributions")


def loss(e):
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    wanted=[r for r in e["data"] if r["rho"]==.7 and r["cpu_per_gpu"]==1]
    labels=[r["scenario"][0] for r in wanted]
    for ax,model in zip(axes[0],("linear","curve")):
        has_positive = any(set(r[f"{model}_slowdown_log2_counts"])-{"zero"} for r in wanted)
        for i,r in enumerate(wanted):
            h=r[f"{model}_slowdown_log2_counts"]
            ax.plot(*positive_bins(h),marker=".",color=PALETTE[i],label=labels[i])
        ax.set_title(f"{model.title()} positive slowdown")
        if has_positive:
            ax.set_xlabel("Log2 fractional slowdown, interval floor")
            ax.set_ylabel("Job-rounds")
            ax.legend()
        else:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(.5,.5,"No positive slowdown among evaluated job-rounds",ha="center",
                    va="center",transform=ax.transAxes,color="#454e59")
    lin_zeros=[r["linear_slowdown_log2_counts"].get("zero",0) for r in wanted]
    curve_zeros=[r["curve_slowdown_log2_counts"].get("zero",0) for r in wanted]
    pos=np.arange(len(labels))
    axes[1,0].bar(pos-.15,lin_zeros,.3,label="Linear"); axes[1,0].bar(pos+.15,curve_zeros,.3,label="Curve")
    axes[1,0].set_xticks(pos,labels); axes[1,0].set_title("Zero slowdown"); axes[1,0].legend()
    missing=[100*r.get("curve_extrapolation_missing",0)/r["valid_job_rounds"] for r in wanted]
    coverage = axes[1,1].bar(labels,missing,color=PALETTE)
    axes[1,1].bar_label(coverage,fmt="%.2f%%",padding=3)
    axes[1,1].set_ylim(0,112)
    axes[1,1].set_title("Curve extrapolation left missing (%)")
    fig.suptitle("Predicted slowdown at 1 core/GPU, ρ=0.7 · derived / proxy / assumption")
    save(fig,"slowdown")


def jpeg():
    p = ROOT/"data/cpu_benchmark/224x224/processed/warm_summary.json"
    rows = sorted(read(p)["configs"],key=lambda t:(t["cores"],t["workers"],t["batch"],t["prefetch"]))
    figures, axes = plt.subplots(2,1,figsize=(11,7),sharex=True,layout="constrained")
    settings = [f"{r['cores']} / {r['workers']}\nB{r['batch']}, PF{r['prefetch']}" for r in rows]
    for i,(key,title,scale) in enumerate((("images_per_second","Images / second",1),
                                         ("cpu_seconds_per_image","CPU milliseconds / image",1000))):
        stats = [r["stats"][key] for r in rows]
        means = [d["mean"]*scale for d in stats]
        ci = [(d["ci95_high"]-d["mean"])*scale for d in stats]
        axes[i].bar(settings,means,yerr=ci,capsize=4,color=PALETTE[i],alpha=.87)
        axes[i].set_ylabel(title)
        axes[i].grid(axis="y",alpha=.18)
    axes[-1].set_xlabel("Physical cores / workers · batch and prefetch settings")
    figures.suptitle("224×224 real JPEG pipeline · warm-cache measured\nFive 60 s runs per configuration · 95% confidence intervals")
    save(figures,"jpeg_warm")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",nargs="?",choices=("jpeg","all"),default="all")
    if parser.parse_args().stage=="all":
        e=read(OUT/"ratio_sweep.json")
        baseline()
        sweep(e["data"])
        heatmap()
        demand(e)
        loss(e)
    jpeg()
