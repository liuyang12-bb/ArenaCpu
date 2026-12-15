"""Plot low and high load opportunity frequencies from windows.csv."""
import csv
from pathlib import Path
import os
from task2_8_prepare import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager


def main():
    out = ROOT / "results/task3_0"
    with (out / "windows.csv").open(encoding="utf8") as f:
        data = {(r["run"],r["window"]):r for r in csv.DictReader(f)}
    names = sorted({k for k,w in data})
    zh = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
               if n in {x.name for x in fontManager.ttflist}), None)
    if zh:
        plt.rcParams["font.sans-serif"] = [zh, "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=150)
    fig.subplots_adjust(left=.118, right=.965, top=.73, bottom=.2, wspace=.31)
    navy, teal, orange = "#132F4B", "#047B78", "#C54B18"
    labels = [f"{n[1]} CPU  /  {n[4:]}" + (" *" if int(data[n,"all"]["guard_count"]) else "") for n in names]
    title = ("高负载下，固定作业后的 GPU 配置选择空间缩小" if zh else
             "Fewer GPU configuration choices under high load")
    fig.text(.025,.9,title,fontsize=17,color=navy,weight="bold")
    for ax, col, label in zip(axes, ["flexible_same_job","same_job_strict"],
            ["同一作业可选多个配置" if zh else "Multiple options for the same job",
             "同一作业有更优的严格命中配置" if zh else "Better exact-match option for the same job"]):
        ax.set_title(label,loc="left",fontsize=12,color=navy,pad=13)
        for idx,n in enumerate(names):
            rows = [data[n,w] for w in ("0-239","960-1439")]
            a,b = [100*int(r[col])/int(r["upgrades_taken"]) for r in rows]
            ax.plot([a,b],[idx,idx],lw=3,color="#D4DFE7",zorder=1)
            for val, color in [(a,teal),(b,orange)]:
                ax.scatter(val,idx,s=42,color=color,zorder=2,lw=0)
                ax.annotate(f"{val:.1f}%",(val,idx),xytext=(7,0),textcoords="offset points",
                            color=color,fontsize=9,va="center")
        ax.set_yticks(range(6), labels if ax is axes[0] else [], color=navy)
        ax.set_ylim(5.6,-.6)
        ax.set_xlim(-3,115) if ax is axes[0] else ax.set_xlim(-1,30)
        ax.set_xticks([0,25,50,75,100] if ax is axes[0] else [0,5,10,15,20,25])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9)
        ax.grid(axis="x",color="#E8EDF1",linewidth=.7)
        ax.set_axisbelow(True)
    fig.text(.025,.078,"●  0–239",color=teal,fontsize=10)
    fig.text(.14,.078,"●  960–1439",color=orange,fontsize=10)
    note = ("分母为对应窗口内 Arena 实际选择的升级步数。* 表示触发换位兼容处理。"
            if zh else "Share of selected Arena upgrade steps.   * Conditional swap fallback triggered.")
    fig.text(.30,.078,note,fontsize=9,color=navy)
    fig.savefig(out / "opportunity.png",facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
