"""Plot paired gains against Share, keeping the two budgets and all seeds visible."""
import argparse
import csv
from pathlib import Path
import os
from task2_8_prepare import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import MaxNLocator

NAVY, MUTED, LIGHT = "#142f47", "#52687a", "#e2e8ef"
TEAL, RUST = "#00796d", "#bb4725"
NAMES = dict(prop="Prop", idle="Idle", gpu_norm="GPU-Norm", host_aware="HostAware",
             host_upgrade="Host-Upgrade", host_arrival="Host-Arrival", gpu_rank="GPU-Rank", host_rank="Host-Rank")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results/task3_1")
    out = p.parse_args().out
    with (out / "pairs.csv").open(encoding="utf8") as f:
        data = {(int(r["cpu"]), int(r["seed"]), r["policy"]): r for r in csv.DictReader(f)
                if r["scope"] == "all" and r["control"] == "share" and r["rounds"] == "1440"}
    zh = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
               if name in {font.name for font in fontManager.ttflist}), None)
    if zh:
        plt.rcParams["font.sans-serif"] = [zh, "DejaVu Sans"]
    fig = plt.figure(figsize=(12.6, 6.5), dpi=160, facecolor="white")
    title = "相对 Arena-Share 的平均作业完成时间改善率" if zh else "Mean job completion time gains relative to Arena-Share"
    fig.text(.04, .923, title, color=NAVY, fontsize=18, weight="bold")
    fig.text(.04, .867, "Philly   /   794 " + ("个作业全部完成" if zh else "jobs, fully drained")
             + ("     •     正值表示更快，负值表示更慢" if zh else "     |     Positive is faster"), color=MUTED, fontsize=11)
    text = ("3 核 / GPU", "6 核 / GPU") if zh else ("3 CPU / GPU", "6 CPU / GPU")
    for i, (color, label) in enumerate(zip((TEAL, RUST), text)):
        fig.text(.697 + .135 * i, .87, "●   " + label, color=color, fontsize=11, weight="bold")
    axes = [fig.add_axes([.143, .188, .316, .54]), fig.add_axes([.65, .188, .295, .54])]
    for panel, ax in enumerate(axes):
        keys = [(2901, key) for key in NAMES] if panel == 0 else [
            (s, k) for s in (2901, 2902, 2903) for k in ("host_aware", "host_rank")]
        limits = []
        for j, (seed, which) in enumerate(keys):
            for cpu, shift, color in ((3, -.16, TEAL), (6, .16, RUST)):
                row = data[cpu, seed, which]
                x = float(row["mean_jct_gain_pct"])
                limits.append(x)
                y = j + shift
                ax.plot([0, x], [y, y], color=color, alpha=.36, lw=2.8, solid_capstyle="round")
                ax.scatter(x, y, s=30, color=color, zorder=3, linewidth=0)
                mark = "*" if row["guarded"] == "True" else ""
                ax.annotate(f"{x:+.2f}{mark}", (x, y), xytext=(-7 if x < 0 else 7, 0),
                            textcoords="offset points", fontsize=8.5, ha="right" if x < 0 else "left",
                            va="center", color=color)
        if panel == 0:
            labels = list(NAMES.values())
            header = "各方法的平均 JCT · 种子 2901" if zh else "Mean JCT by policy, seed 2901"
        else:
            labels = [f"{s}   " + NAMES[k] for s, k in keys]
            header = "保留或取消单步停止门槛" if zh else "With and without an upgrade veto"
        ax.set_title(header, fontsize=12, color=NAVY, loc="left", pad=15, weight="bold")
        ax.set_yticks(range(len(keys)), labels, color=NAVY)
        ax.set_ylim(len(keys) - .48, -.52)
        spread = max(0, max(limits)) - min(0, min(limits))
        ax.set_xlim(min(0, min(limits)) - .215*spread, max(0, max(limits)) + .20*spread)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.axvline(0, lw=1, color=MUTED)
        for j in ([3.5, 5.5] if not panel else [1.5, 3.5]):
            ax.axhline(j, color=LIGHT, lw=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=9)
        ax.tick_params(axis="x", colors=MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LIGHT, linewidth=.7)
    foot = ("* 配对中至少一次运行触发可选换位保护。三个种子使用相同到达序列，仅改变主机响应模板。"
            if zh else "* A conditional swap was skipped in at least one run. All seeds share one trace.")
    fig.text(.04, .055, foot, color=MUTED, fontsize=9)
    fig.savefig(out / "jct.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
