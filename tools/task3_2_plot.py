"""Show each seed's paired reductions, preserving the separate scales for wait time."""
import argparse
import csv
from pathlib import Path

from task3_1_plot import plt, fontManager, MaxNLocator, NAVY, MUTED, LIGHT, TEAL, RUST
from task3_2_matrix import BASE

CONTROLS = (("host_rank", "Host-Rank", TEAL), ("share", "Arena-Share", "#3b6099"),
            ("retry_only", "Retry-only", RUST))
SEEDS = (2901, 2902, 2903)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE)
    out = p.parse_args().out
    with (out / "pairs.csv").open(encoding="utf8") as f:
        data = {(int(r["cpu"]), int(r["seed"]), r["control"]): r for r in csv.DictReader(f)
                if r["scope"] == "all" and r["policy"] == "joint_retry" and r["rounds"] == "1440"
                and r["ram"] == "62.5" and r["cpu"] in ("3", "6")}
    zh = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
               if s in {font.name for font in fontManager.ttflist}), None)
    if zh:
        plt.rcParams["font.sans-serif"] = [zh, "DejaVu Sans"]
    fig = plt.figure(figsize=(12.7, 8.4), dpi=156, facecolor="white")
    title = "主动分配与缩卡重试能否同时缩短 JCT 和排队时间？" if zh else "Can active quotas and a smaller retry cut both JCT and waiting?"
    fig.text(.04, .935, title, fontsize=17, weight="bold", color=NAVY)
    sub = ("Philly    /    每组 794 个作业    /    正值表示组合策略耗时更少" if zh
           else "Philly   /   794 jobs per run   /   Positive values favor Joint-retry")
    fig.text(.04, .884, sub, fontsize=10, color=MUTED)
    for i, (_, name, color) in enumerate(CONTROLS):
        fig.text(.61 + .122*i, .884, "●  " + name, fontsize=10, weight="bold", color=color)
    keys = ("mean_jct_gain_pct", "mean_queue_reduction_s")
    headers = ("平均 JCT 缩短比例", "每作业平均排队减少秒数") if zh else ("Mean JCT reduction", "Mean wait reduction (s)")
    for col, header in enumerate(headers):
        fig.text(.167 + .442*col, .817, header, fontsize=12, color=NAVY, weight="bold")
    for i, cpu in enumerate((3, 6)):
        y0 = .518 - i*.369
        fig.text(.038, y0+.13, f"{cpu} " + ("核" if zh else "CPU") + "\n/ GPU", fontsize=11.5,
                 weight="bold", color=NAVY, va="center")
        for col, field in enumerate(keys):
            ax = fig.add_axes([.167+.442*col, y0, .35, .27])
            limits = [0.]
            for j, seed in enumerate(SEEDS):
                for t, (control, _, color) in enumerate(CONTROLS):
                    r = data[cpu, seed, control]
                    x = float(r[field])
                    limits.append(x)
                    y = j + .26*(t-1)
                    ax.plot([0, x], [y, y], lw=3, color=color, alpha=.33, solid_capstyle="round")
                    ax.scatter(x, y, s=23, linewidth=0, color=color, zorder=3)
                    label = (f"{x:+.2f}%" if not col else f"{x:+.1f}") + ("*" if r["guarded"] == "True" else "")
                    ax.annotate(label, (x, y), xytext=(6 if x >= 0 else -6, 0),
                                textcoords="offset points", va="center", ha="right" if x < 0 else "left",
                                fontsize=8.8, color=color)
            ax.set_yticks(range(3), SEEDS if not col else [""]*3, fontsize=10, color=NAVY)
            ax.set_ylim(2.49, -.49)
            span = max(limits)-min(limits) or 1.
            ax.set_xlim(min(limits)-span*.24, max(limits)+span*.24)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            if not col:
                ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
            ax.tick_params(length=0, pad=7)
            ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=LIGHT, lw=.7)
            ax.axvline(0, color=MUTED, lw=1)
            for y in (.5, 1.5):
                ax.axhline(y, lw=.7, color=LIGHT)
    fig.text(.04, .058,
             ("每行按标签种子配对，同一颜色表示相同对照。Retry-only 保留排队保护和重试，主机资源按卡共享。"
              if zh else "Within each label seed, Retry-only keeps queue protection and retries with shared host resources."),
             color=MUTED, fontsize=9.5)
    fig.text(.04, .023, ("* 表示配对中至少一方触发过可选换位保护。各面板横轴刻度不同，三个种子使用相同提交序列。"
                         if zh else "* At least one run skipped an optional swap. Axes vary across panels. Seeds share one arrival trace."),
             color=MUTED, fontsize=9.5)
    fig.savefig(out / "paired.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
