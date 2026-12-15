"""Draw paired means and individual label assignments on held-out traces."""
import argparse
import csv
from pathlib import Path

from task3_1_plot import plt, fontManager, MaxNLocator, NAVY, MUTED, LIGHT, TEAL, RUST
from task3_3_matrix import BASE, SEEDS

TRACES = {"philly": "Philly", "helios": "Helios", "pai": "PAI"}
COLS = ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_reduction_s")
LABELS = {"share": "Arena-Share", "host_rank": "Host-Rank", "retry_only": "Retry-only"}


def read(out, name, control):
    with (out / name).open(encoding="utf-8") as f:
        return [x for x in csv.DictReader(f) if x["scope"] == "all" and x["policy"] == "joint_retry"
                and x["control"] == control]


def render(out, control, zh):
    pairs = read(out, "pairs.csv", control)
    summary = read(out, "window_summary.csv", control)
    keys = [(trace, cpu) for trace in TRACES for cpu in (3, 6)]
    data = {(r["trace_type"], int(r["cpu"])): r for r in summary}
    details = {(r["trace_type"], int(r["cpu"]), int(r["seed"])): r for r in pairs}
    if set(keys) != data.keys() or len(details) != len(keys) * len(SEEDS):
        raise ValueError("Plot requires all three traces, two budgets and all five seeds")
    fig = plt.figure(figsize=(13, 6.45), dpi=148, facecolor="white")
    title = (f"留出负载上的组合策略  /  相对 {LABELS[control]}" if zh else
             f"Joint-retry on held-out arrivals  /  vs {LABELS[control]}")
    fig.text(.035, .915, title, fontsize=18, color=NAVY, weight="bold")
    fig.text(.035, .854, ("每个圆点对应一个标签种子，菱形为五次配对平均值。正值表示组合策略耗时更少。"
                          if zh else "Each dot is a label seed. Diamonds are paired means. Positive is faster."),
             fontsize=10.5, color=MUTED)
    headers = ("平均 JCT 缩短比例", "P95 JCT 缩短比例", "平均排队减少秒数") if zh else (
        "Mean JCT reduction", "P95 JCT reduction", "Mean wait reduction (s)")
    for col, field in enumerate(COLS):
        left = .16 + col * .277
        fig.text(left, .749, headers[col], fontsize=11.5, weight="bold", color=NAVY)
        ax = fig.add_axes([left, .205, .182, .505])
        ax.spines[:].set_visible(False)
        ax.set_ylim(5.5, -.5)
        limits = [0.]
        for row, (trace, cpu) in enumerate(keys):
            x = float(data[trace, cpu][field])
            values = [float(details[trace, cpu, seed][field]) for seed in SEEDS]
            color = TEAL if cpu == 3 else RUST
            limits.extend(values)
            ax.plot([min(values), max(values)], [row, row], lw=2.5, color=color,
                    alpha=.27, zorder=1, solid_capstyle="round")
            for i, v in enumerate(values):
                ax.scatter(v, row+(i-2)*.077, s=14, linewidth=0, color=color, alpha=.58, zorder=2)
            ax.scatter(x, row, marker="D", s=53, facecolor=color, edgecolors="white", linewidths=.9, zorder=3)
            if col == 2:
                label = ("均为零" if zh else "all zero") if int(data[trace, cpu]["zero_queue_ties"]) == len(SEEDS) else f"{x:+.1f}"
            else:
                label = f"{x:+.2f}%"
            ax.text(1.35, row, label, transform=ax.get_yaxis_transform(), color=color,
                    fontsize=10, weight="bold", ha="right", va="center")
            if col == 0:
                ax.text(-.13, row, f"{cpu} 核" if zh else f"{cpu} CPU", transform=ax.get_yaxis_transform(),
                        color=color, ha="right", va="center", weight="bold", fontsize=10)
                if cpu == 3:
                    ax.text(-.69, row+.5, TRACES[trace], transform=ax.get_yaxis_transform(), color=NAVY,
                            ha="left", va="center", weight="bold", fontsize=11.3)
        span = max(limits)-min(limits) or 1.
        ax.set_xlim(min(limits)-.08*span, max(limits)+.08*span)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(4))
        if col < 2:
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.axvline(0, lw=1.1, color=MUTED, zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LIGHT, lw=.7)
        ax.tick_params(length=0, pad=7, labelsize=9, colors=MUTED)
        for k in (1.5, 3.5):
            ax.axhline(k, lw=.8, color=LIGHT, xmax=1.35, clip_on=False)
    fig.text(.035, .081, ("每卡 3 核或 6 核，内存 62.5 GB。每条轨迹内保留相同提交序列，五个种子只改变主机响应标签。"
                           if zh else "3 or 6 cores and 62.5 GB per GPU. Seeds change host-response labels on identical arrivals."),
             fontsize=9.7, color=MUTED)
    fig.text(.035, .034, ("JCT 含等待与运行。平均排队计入零等待及暂停后的等待。区间线展示观测范围。"
                           if zh else "JCT includes waiting and service. Wait includes zeros and suspensions. Lines show observed ranges."),
             fontsize=9.7, color=MUTED)
    fig.savefig(out / f"vs_{control}.png", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE)
    out = p.parse_args().out
    zh = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
               if s in {font.name for font in fontManager.ttflist}), None)
    if zh:
        plt.rcParams["font.sans-serif"] = [zh, "DejaVu Sans"]
    for control in LABELS:
        render(out, control, zh)


if __name__ == "__main__":
    main()
