"""Draw paired changes and window-level contributions for Task 3.6."""
import argparse
from pathlib import Path

from task3_1_plot import plt, NAVY, MUTED, LIGHT, TEAL, RUST, MaxNLocator
from task3_4_plot import style
from task3_4_effects import read
from task3_6_matrix import BASE, SEEDS, LOADS

METRICS = (("mean_jct_gain_pct", "平均 JCT 缩短率（%）", 1),
           ("p95_jct_gain_pct", "P95 JCT 缩短率（%）", 1),
           ("mean_queue_reduction_s", "平均排队减少（分钟）", 60))
GOLD = "#a36512"


def axes(fig, i, count, title, labels, limits):
    ax = fig.add_axes([.14 + .293*i, .155, .221, .58])
    ax.set_ylim(-.6, count-.4)
    ax.set_xlim(*limits)
    ax.set_yticks(range(count), labels[::-1] if i == 0 else [""]*count)
    ax.set_title(title, pad=17, fontsize=12, color=NAVY, weight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.tick_params(length=0, colors=MUTED, labelsize=10, pad=7)
    ax.grid(axis="x", color=LIGHT, linewidth=.75, zorder=0)
    ax.axvline(0, c=MUTED, lw=1, zorder=1)
    if i == 0:
        ax.axvline(20, color=GOLD, lw=1.4, ls="--")
    return ax


def render(base, primary):
    rows = [r for r in read(base / ("pairs.csv" if primary else "summary.csv"))
            if r["scope"] == "all" and r["control"] == "share" and r["policy"] == "preview"]
    if primary:
        rows = sorted((r for r in rows if r["scenario"] == "high" and r["cpu"] == "6"),
                      key=lambda r: int(r["seed"]))
        if [int(r["seed"]) for r in rows] != list(SEEDS):
            raise ValueError("Missing window")
        title = "主场景的八个作业窗口"
        desc = "每卡 6 核   /   名义负载 3 倍   /   各窗 256 个作业   /   窗口按原始提交顺序排列"
        labels = [f"窗口 {int(r['seed'])-3600:02}" for r in rows]
    else:
        rows.sort(key=lambda r: (-int(r["cpu"]), LOADS[r["scenario"]]))
        if len(rows) != 6:
            raise ValueError("Missing load level")
        title = "不同竞争程度下的整批作业表现"
        desc = "每组 2,048 个作业   /   圆点为全量估计，横线为按窗口配对重抽的 95% 区间"
        labels = [f"{r['cpu']} 核   ·   {LOADS[r['scenario']]:g} 倍" for r in rows]
    fig = plt.figure(figsize=(13.6, 6.4), dpi=145, facecolor="white")
    fig.text(.04, .902, title, fontsize=19, weight="bold", color=NAVY)
    fig.text(.96, .906, "Preview   /   Arena-Share", ha="right", fontsize=12, color=TEAL, weight="bold")
    fig.text(.04, .839, desc, fontsize=11, color=MUTED)
    for i, (field, name, div) in enumerate(METRICS):
        values = [float(r[field])/div for r in rows]
        lower = values if primary else [float(r[field+"_lo95"])/div for r in rows]
        upper = values if primary else [float(r[field+"_hi95"])/div for r in rows]
        lo, hi = min(0, *lower, *values), max(20 if i == 0 else 0, *upper, *values)
        span = max(1., hi-lo)
        ax = axes(fig, i, len(rows), name, labels, (lo-.095*span, hi+.09*span))
        for j, v in enumerate(values):
            y = len(rows)-1-j
            if not primary and j in (1, 4):
                ax.axhspan(y-.46, y+.46, color="#edf6f4", zorder=-1)
            color = TEAL if v > 0 else RUST if v < 0 else MUTED
            if primary:
                ax.barh(y, v, height=.36, color=color, zorder=3)
            else:
                ax.plot((lower[j], upper[j]), (y, y), color=color, lw=2.2, solid_capstyle="round", zorder=3)
                ax.scatter([v], [y], s=72, c=color, zorder=4, edgecolors="white", linewidths=1)
            ax.text(1.03, y, f"{v:+.2f}", transform=ax.get_yaxis_transform(), color=color, fontsize=9.5,
                    ha="left", va="center", weight="bold")
        if not primary:
            ax.axhline(2.5, color=LIGHT, lw=1.2)
    fig.text(.04, .052, "正值表示耗时减少，负值表示耗时增加。金色虚线标记平均 JCT 缩短 20% 的目标。",
             color=MUTED, fontsize=10)
    fig.text(.96, .052, "320 张异构 GPU   /   1、2、4 卡请求   /   半合成模拟",
             ha="right", color=MUTED, fontsize=10)
    fig.savefig(base / ("windows.png" if primary else "pressure.png"))
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    args = p.parse_args()
    style()
    render(args.base, False)
    render(args.base, True)
