"""Render the preregistered all-job contrasts and the offline one-round opportunity set."""
import argparse
from pathlib import Path

from task3_1_plot import plt, NAVY, MUTED, LIGHT, TEAL, RUST, MaxNLocator
from task3_4_plot import style
from task3_4_effects import read
from task3_7_matrix import BASE, MIXES

GOLD = "#a86a18"
BLUE = "#39739a"


def canvas(title, subtitle, right, foot, height=6.3):
    fig = plt.figure(figsize=(13.8, height), dpi=140, facecolor="white")
    fig.text(.042, .905, title, fontsize=19, weight="bold", color=NAVY)
    fig.text(.955, .907, right, fontsize=11, weight="bold", color=TEAL, ha="right")
    fig.text(.042, .84, subtitle, fontsize=11, color=MUTED)
    fig.text(.042, .045, foot, fontsize=10, color=MUTED)
    return fig


def clean(ax, title, horizontal=False):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=10, pad=7)
    ax.set_title(title, color=NAVY, weight="bold", fontsize=12, pad=14)
    ax.grid(axis="x" if horizontal else "y", color=LIGHT, lw=.85)
    if horizontal:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def finish(fig, base, name):
    fig.savefig(base/(name+".png"))
    plt.close(fig)


def impact(base):
    data = {(int(r["mix"]), r["capped"] == "True"): r for r in read(base/"summary.csv")
            if r["scope"] == "all" and r["load"] == "3" and r["cpu"] == "6"}
    fig = canvas("单卡请求占比上升后，整批作业表现如何？",
                 "3 倍名义负载，每卡 6 核。每个点含 8 窗共 1,280 个作业，横线为按窗口配对重抽的 95% 区间。",
                 "3.7A     /     Preview 相对 Arena-Share",
                 "正值表示改善。两种策略在同一行采用相同的扩卡规则。金色虚线标记平均 JCT 缩短 20% 的目标。")
    labels = [f"{m}%    {'限卡' if cap else '自由'}" for m, cap in data]
    metrics = (("mean_jct_gain_pct", "平均 JCT 缩短率（%）", 1),
               ("p95_jct_gain_pct", "P95 JCT 缩短率（%）", 1),
               ("mean_queue_reduction_s", "每作业少排队（分钟）", 60))
    for i, (k, title, div) in enumerate(metrics):
        ax = fig.add_axes([.134+.294*i, .15, .222, .585])
        clean(ax, title, True)
        ax.set_ylim(-.6, len(labels)-.4)
        ax.set_yticks(range(len(labels)), labels[::-1] if i == 0 else [""]*len(labels))
        ax.axhspan(-.46, 1.46, color="#edf7f4", zorder=-2)
        ax.axvline(0, color=MUTED, lw=1)
        if not i:
            ax.axvline(20, color=GOLD, ls="--", lw=1.3)
        values = []
        for j, ((m, cap), r) in enumerate(data.items()):
            y = len(labels)-1-j
            if j and j%2 == 0:
                ax.axhline(y+.5, color=LIGHT, lw=.85)
            point, left, right = [float(r[k+s])/div for s in ("", "_lo95", "_hi95")]
            values.extend([left, right, point])
            color = RUST if point < 0 else BLUE if cap else TEAL
            ax.plot((left, right), (y, y), color=color, lw=2.3, solid_capstyle="round")
            ax.scatter([point], [y], s=67, c=color, marker="s" if cap else "o",
                       edgecolors="white", linewidths=.9, zorder=3)
            ax.text(1.035, y, f"{point:+.2f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=9.6, weight="bold", color=color)
        lo, hi = min(0, *values), max(20 if i == 0 else 0, *values)
        ax.set_xlim(lo-.08*(hi-lo), hi+.08*(hi-lo))
    finish(fig, base, "impact")


def opportunity(base):
    rows = [r for r in read(base/"headroom_summary.csv") if r["scope"] == "all" and r["load"] == "3"]
    fig = canvas("跨节点调配还能增加多少当轮进度？",
                 "3 倍名义负载，固定 GPU 型号和卡数。左侧标注每卡 CPU 核数和单卡请求占比，横轴为整批进度增幅（%），各列刻度不同。",
                 "3.7B     /     Preview 自由扩卡回放",
                 "前三列为每节点每轮至多一个动作的最优组合。池化上界放宽了物理节点限制。进度增量不能直接换算为 JCT 缩短率。")
    fields = (("free", "不计新增成本", NAVY), ("paid", "计入迁移成本", TEAL),
              ("safe", "计成本且无人受损", BLUE), ("pool_upper", "同型号池化上界", GOLD))
    rows.sort(key=lambda r: (-int(r["cpu"]), int(r["mix"])))
    labels = [f"{r['cpu']} 核   ·   {r['mix']}%" for r in rows]
    for i, (metric, title, color) in enumerate(fields):
        ax = fig.add_axes([.133+.218*i, .15, .157, .58])
        clean(ax, title, True)
        ax.set_ylim(-.6, 7.6)
        ax.set_yticks(range(8), labels[::-1] if i == 0 else [""]*8)
        values = [float(r[metric+"_pct"]) for r in rows]
        upper = max(values)*1.08
        ax.set_xlim(0, upper)
        ax.axhline(3.5, color=MUTED, lw=.8, ls="--")
        for j, v in enumerate(values):
            y = 7-j
            ax.barh(y, v, height=.38, color=color)
            ax.text(1.04, y, f"{v:.3f}" if i != 3 else f"{v:.2f}",
                    transform=ax.get_yaxis_transform(), ha="left", va="center",
                    color=color, fontsize=9.5, weight="bold")
    finish(fig, base, "opportunity")


def composition(base):
    # Track fixed identities as the surrounding mix changes. Do not reweight
    # the original subgroup to simulate an unobserved aggregate.
    def active(r):
        return r["load"] == "3" and r["cpu"] == "6" and r["capped"] == "False"
    summary = {(int(r["mix"]), r["scope"]): float(r["mean_jct_gain_pct"])
               for r in read(base/"summary.csv") if active(r)}
    fixed = {int(r["mix"]): float(r["jct_pp"]) for r in read(base/"cohorts.csv")
             if active(r) and r["cohort"] == "fixed_single"}
    actual = {(int(r["mix"]), r["policy"]): r for r in read(base/"fixed_single.csv") if r["capped"] == "False"}
    fig = canvas("同一批单卡作业，置于四种负载中",
                 "每卡 6 核、3 倍名义负载、允许扩卡。固定 384 个始终请求单卡的作业，对照为 Arena-Share。",
                 "3.7A     /     作业构成诊断",
                 "横轴为集群单卡请求占比。中图和右图只统计固定作业，分母为实际运行作业轮。各配比按参考负载调整了提交间隔。")
    for i, (title, metric) in enumerate((("平均 JCT 缩短率（%）", None),
                                       ("固定作业平均分配卡数", "mean_assigned_cards"),
                                       ("固定作业在 A100 上的运行占比（%）", "a100_active_pct"))):
        ax = fig.add_axes([.069+.318*i, .225, .255, .495])
        clean(ax, title)
        if i == 0:
            lines = [("固定作业", TEAL, [fixed[m] for m in MIXES]),
                     ("整批作业", NAVY, [summary[m, "all"] for m in MIXES])]
        else:
            lines = [(label, color, [float(actual[m, p][metric]) for m in MIXES])
                     for label, color, p in (("Preview", TEAL, "preview"), ("Arena-Share", NAVY, "share"))]
        lo, hi = min(min(v) for _, _, v in lines), max(max(v) for _, _, v in lines)
        span = max(hi - lo, hi*.30)
        ax.set_xlim(22, 98)
        ax.set_ylim(max(0, lo-.33*span), hi+.26*span)
        ax.set_xticks(MIXES, [str(x)+"%" for x in MIXES])
        for j, (label, color, series) in enumerate(lines):
            ax.plot(MIXES, series, color=color, label=label, lw=2.3, marker="o" if not j else "s")
            for k, (m, value) in enumerate(zip(MIXES, series)):
                above = value >= lines[1-j][2][k] if not j else value > lines[0][2][k]
                dy = 11 if above else -13
                ax.annotate(f"{value:.2f}", (m, value), xytext=(0, dy), textcoords="offset points",
                            color=color, fontsize=9.3, ha="center", va="center", weight="bold",
                            bbox=dict(facecolor="white", edgecolor="none", pad=.6))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, fontsize=9,
                  labelcolor=MUTED, ncol=2, handlelength=1.6)
    finish(fig, base, "composition")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    args = p.parse_args()
    style()
    impact(args.base)
    opportunity(args.base)
    composition(args.base)
