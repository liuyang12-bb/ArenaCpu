"""Visualize paired changes and distinguish restoration opportunities from actual speeds."""
import argparse
from pathlib import Path
from statistics import fmean

from task2_8_prepare import ROOT
from task3_1_plot import plt, fontManager, NAVY, MUTED, LIGHT, TEAL, RUST, MaxNLocator
from task3_4_effects import read

LABELS = {"joint_retry": "原组合", "admit": "仅改接纳", "recover": "仅改恢复", "combined": "两项同时"}
CHANGES = ("admit", "recover", "combined")
STYLES = ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_reduction_s")
TITLES = ("平均 JCT 缩短率  (%)", "P95 JCT 缩短率  (%)", "平均等待减少量  (秒)")


def style():
    names = {font.name for font in fontManager.ttflist}
    zh = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in names), None)
    if zh is None:
        raise RuntimeError("Install a Chinese font to render this figure")
    plt.rcParams.update({"font.sans-serif": [zh, "DejaVu Sans"], "axes.unicode_minus": False})


def changes(path):
    rows = [r for r in read(path / "pairs.csv") if r["scope"] == "all" and r["control"] == "joint_retry"]
    cpus = sorted({r["cpu"] for r in rows}, reverse=True)
    seeds = sorted({r["seed"] for r in rows})
    n = len(cpus)
    fig = plt.figure(figsize=(13.6, 3.0 + 2.7 * n), dpi=155, facecolor="white")
    fig.text(.043, .912, "改变缩卡接纳和恢复优先级后，整批作业表现如何？", color=NAVY,
             fontsize=19, weight="bold")
    caption = f"Philly   /   每次 {rows[0]['jobs']} 个作业   /   对照为 Joint-Retry"
    fig.text(.044, .85, caption, color=MUTED, fontsize=11)
    key = f"小圆点为 {len(seeds)} 个标签种子，菱形为均值" if len(seeds) > 1 else "菱形为开发段单次配对"
    fig.text(.957, .85, key, color=MUTED, fontsize=11, ha="right")
    for metric, (k, title) in enumerate(zip(STYLES, TITLES)):
        m = max(1., max(abs(float(r[k])) for r in rows))
        for i, cpu in enumerate(cpus):
            ax = fig.add_axes([.167 + .278 * metric, .155 + (n - 1 - i) * (.636 / n), .234, .474 / n])
            ax.set_xlim(-1.45*m, 1.45*m)
            ax.set_ylim(-.53, 2.53)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True, prune="both"))
            ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=9, pad=5)
            ax.set_yticks([2, 1, 0], [LABELS[p] if metric == 0 else "" for p in CHANGES],
                          fontsize=11, color=NAVY)
            if i == 0:
                ax.set_title(title, color=NAVY, fontsize=12, pad=15, weight="bold")
            if metric == 0:
                ax.text(-.47, .5, f"{cpu} 核\n每卡", ha="center", va="center", transform=ax.transAxes,
                        color=MUTED, fontsize=11, weight="bold", linespacing=1.55)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(axis="x", color=LIGHT, lw=.7)
            ax.axvline(0, color=MUTED, lw=1.1)
            for j, policy in enumerate(CHANGES):
                subset = sorted((r for r in rows if r["cpu"] == cpu and r["policy"] == policy),
                                key=lambda r: r["seed"])
                assert [r["seed"] for r in subset] == seeds
                values = [float(r[k]) for r in subset]
                avg = fmean(values)
                y = 2 - j
                color = TEAL if avg >= 0 else RUST
                if len(values) > 1:
                    ax.plot([min(values), max(values)], [y, y], lw=2, color="#acbbc7", zorder=2)
                    ax.scatter(values, [y] * len(values), s=25, facecolor="#89a1b4", edgecolor="white",
                               linewidths=.6, zorder=3)
                ax.scatter([avg], [y], s=65, marker="D", color=color, edgecolor="white", zorder=4)
                ax.annotate(f"{avg:+.2f}", (avg, y), xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=10, color=color, weight="bold")
    fig.text(.044, .047, "右侧正值表示缩短，左侧负值表示变长。两档 CPU 的坐标范围按列统一。"
             if n == 2 else "右侧正值表示缩短，左侧负值表示变长。", fontsize=10, color=MUTED)
    fig.savefig(path / "changes.png")
    plt.close(fig)


def opportunities(path):
    rows = { (r["cpu"], r["policy"]): r for r in read(path / "recovery.csv") }
    cpus = sorted({key[0] for key in rows}, reverse=True)
    n = len(cpus)
    fig = plt.figure(figsize=(13, 6.1), dpi=155, facecolor="white")
    fig.text(.045, .89, "缩卡之后，有多少作业真正恢复了速度？", fontsize=18, weight="bold", color=NAVY)
    fig.text(.045, .819, "按首次缩卡接纳的作业次分类，数字为计数。同一作业在不同标签下分别计入。", fontsize=11, color=MUTED)
    palette = (TEAL, "#de9c5e", "#d9e3ed")
    for x, label, color in zip((.05, .285, .562),
            ("达过目标速度", "未达标，有达标候选", "未达标，从未看到达标候选"), palette):
        fig.text(x, .732, "■", color=color, fontsize=15)
        fig.text(x + .022, .735, label, fontsize=10.5, color=NAVY)
    for i, cpu in enumerate(cpus):
        ax = fig.add_axes([.112 + i*.47, .179, .36 if n == 2 else .8, .443])
        ax.set_title(f"每卡 {cpu} 核", loc="left", fontsize=12, color=NAVY, weight="bold", pad=9)
        ax.set_xlim(0, 122)
        ax.set_ylim(-.5, 3.5)
        ax.set_xticks([0, 25, 50, 75, 100], [f"{k}%" for k in (0, 25, 50, 75, 100)])
        ax.set_yticks([3, 2, 1, 0], list(LABELS.values()), fontsize=10, color=NAVY)
        ax.tick_params(axis="x", length=0, labelsize=9, colors=MUTED)
        ax.tick_params(axis="y", length=0, pad=11)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j, name in enumerate(LABELS):
            r = rows[cpu, name]
            total, yes, no, never = [int(r[k]) for k in ("admitted", "speed_count", "never", "no_target_option")]
            assert yes + no == total and no >= never
            left, y = 0, 3-j
            for value, color in zip((yes, no-never, never), palette):
                w = 100*value / total if total else 0
                ax.barh(y, w, height=.59, left=left, color=color)
                if w >= 8:
                    ax.text(left+w/2, y, str(value), ha="center", va="center", fontsize=10, weight="bold",
                            color="white" if color == TEAL else NAVY)
                elif value:
                    ax.text(left+w/2, y+.34, str(value), ha="center", va="bottom", fontsize=8, color=NAVY)
                left += w
            ax.text(103, y, f"共 {total}", color=MUTED, va="center", fontsize=9)
    fig.text(.045, .051, "达标以最终配额下的有效吞吐为准。候选按共享配额预测。各策略的接纳对象不同，比例不能直接用作因果比较。",
             color=MUTED, fontsize=10)
    fig.savefig(path / "recovery.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/task3_4/main")
    args = parser.parse_args()
    style()
    changes(args.out)
    opportunities(args.out)
