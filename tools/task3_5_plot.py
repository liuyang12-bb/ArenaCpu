"""Generate paired labels and committed-vs-selected prediction error plots."""
import argparse
from pathlib import Path
from statistics import fmean

from task2_8_prepare import ROOT
from task3_1_plot import plt, NAVY, MUTED, LIGHT, TEAL, RUST, MaxNLocator
from task3_4_effects import read
from task3_4_plot import style

NAMES = dict(preview="配额试算", protect="恢复保护", cpu_first="CPU 优先",
             combined="三项组合", fixed_ram="组合固定缓存")
METRICS = ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_reduction_s")
TITLES = ("平均 JCT 缩短率", "P95 JCT 缩短率", "平均排队节省")


def changes(path):
    rows = [r for r in read(path/"pairs.csv") if r["scope"] == "all" and r["control"] == "recover"]
    seeds = sorted({r["seed"] for r in rows})
    cpus = sorted({r["cpu"] for r in rows}, reverse=True)
    n = len(cpus)
    fig = plt.figure(figsize=(13.8, 3.5+3.25*n), dpi=145, facecolor="white")
    fig.text(.043, .921, "相对 Recover，各项改动让作业提前完成了吗？", fontsize=19, weight="bold", color=NAVY)
    fig.text(.044, .863, f"Philly　/　每次 {rows[0]['jobs']} 个作业　/　每卡 62.5 GB　/　"
             + ("浅色圆点为五个标签种子，菱形为均值" if len(seeds) > 1 else "开发段单个标签种子"),
             fontsize=11, color=MUTED)
    for col, (title, key) in enumerate(zip(TITLES, METRICS)):
        x = .17+.274*col
        for section, cpu in enumerate(cpus):
            m = max(.1, max(abs(float(r[key])) for r in rows if col != 2 or r["cpu"] == cpu))
            step = .694/n
            bottom = .113+(n-section-1)*step
            ax = fig.add_axes([x, bottom, .198, .545/n])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xlim(-1.1*m, 1.1*m)
            ax.set_ylim(-.48, 4.48)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, prune="both"))
            ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=6)
            ax.set_yticks(range(5), list(NAMES.values())[::-1] if not col else [""]*5,
                          fontsize=10.5, color=NAVY)
            ax.grid(axis="x", color=LIGHT, linewidth=.75)
            ax.axvline(0, color="#8094a7", lw=1.15, zorder=1)
            ax.axhspan(.5, 1.5, color="#f0f5fa", zorder=-1)
            if not section:
                ax.set_title(title + ("  (秒)" if col == 2 else "  (%)"), fontsize=12.5,
                             color=NAVY, weight="bold", pad=13)
            if not col:
                ax.text(-.55, .5, f"{cpu} 核\n每卡", transform=ax.transAxes,
                        va="center", ha="center", color=MUTED, fontsize=11, weight="bold")
            for y, name in enumerate(reversed(NAMES)):
                points = [r for r in rows if r["cpu"] == cpu and r["policy"] == name]
                assert sorted(r["seed"] for r in points) == seeds
                values = [float(r[key]) for r in points]
                avg = fmean(values)
                color = TEAL if avg > .00001 else RUST if avg < -.00001 else MUTED
                ax.plot([min(values), max(values)], [y, y], lw=2.2, color="#b4c7d7", zorder=2)
                if len(seeds) > 1:
                    ax.scatter(values, [y]*len(values), s=23, color="#8aa5ba",
                               edgecolors="white", linewidths=.5, zorder=3)
                ax.scatter(avg, y, s=65, marker="D", color=color, edgecolors="white", linewidths=.7, zorder=4)
                text = f"{avg:+.2f}" if abs(avg) >= .005 else "0.00" if avg == 0 else ("+<0.01" if avg > 0 else "−<0.01")
                ax.text(1.04, y, text, color=color, va="center", fontsize=10.5, weight="bold",
                        transform=ax.get_yaxis_transform())
    fig.text(.043, .028, "正值表示改善。蓝底标记三项组合。排队列两档 CPU 使用不同刻度。固定缓存组按占卡比例分配相同总量的内存。", fontsize=10, color=MUTED)
    fig.savefig(path/"increment.png")
    plt.close(fig)


def forecasts(path):
    rows = read(path/"summary_telemetry.csv")
    cpus = sorted({r["cpu"] for r in rows}, reverse=True)
    fig = plt.figure(figsize=(12.9, 6.25), dpi=145, facecolor="white")
    fig.text(.045, .89, "方案选中时的预测与轮末执行速度相差多少？", color=NAVY, fontsize=18, weight="bold")
    fig.text(.046, .815, "在同一回放、同一批已选方案上分别计算两种预测的平均绝对百分比误差。越短越好。", color=MUTED, fontsize=11)
    key = [("shared", "共享配额预测", "#839cad"), ("dp", "节点配额试算", TEAL)]
    for i, (_, name, color) in enumerate(key):
        fig.text(.046+.18*i, .735, "■  "+name, color=color, fontsize=12, weight="bold")
    m = max(float(r["selected_"+k+"_mape_pct"]) for r in rows for k, _, _ in key)
    for i, cpu in enumerate(cpus):
        ax = fig.add_axes([.128+.47*i, .176, .324 if len(cpus) > 1 else .74, .45])
        ax.set_title("每卡 "+cpu+" 核", loc="left", pad=10, color=NAVY, fontsize=12, weight="bold")
        ax.set_yticks(range(5), list(NAMES.values())[::-1], fontsize=10)
        ax.set_xlim(0, max(.1,1.27*m))
        ax.tick_params(axis="y", colors=NAVY, length=0, pad=9)
        ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x", color=LIGHT)
        for s in ax.spines.values():
            s.set_visible(False)
        for j, name in enumerate(reversed(NAMES)):
            r, = [r for r in rows if r["cpu"] == cpu and r["policy"] == name]
            for h, (field, _, color) in enumerate(key):
                v = float(r["selected_"+field+"_mape_pct"])
                pos = j + .162 - h*.324
                ax.barh(pos, v, height=.258, color=color, zorder=3)
                ax.annotate(f"{v:.2f}%", xy=(v,pos), xytext=(4,0), textcoords="offset points",
                            color=NAVY, fontsize=9, va="center")
    fig.text(.045, .048, "每个作业每轮只取最后一次被选中的打分方案。同轮后续调度可能改变放置或邻居。这里检验模拟内部的一致性。", fontsize=10, color=MUTED)
    fig.savefig(path/"forecast.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("dev", "main"), required=True)
    path = ROOT/"results/task3_5"/p.parse_args().stage
    style()
    changes(path)
    forecasts(path)
