"""Shared controls and plot styling for the measured CPU benchmark figures."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CPUS = (1, 2, 4, 6, 8, 12, 16)
WORKERS = (0, 1, 2, 4, 8)
COLORS = ("#006782", "#c05c2c", "#328252", "#785091", "#6f632d")
SCENARIOS = {"jpeg_augment": "Wide-ResNet JPEG", "gpt_online": "GPT online", "gpt_preprocessed": "GPT preprocessed"}


def inputs(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--summary", type=Path, default=ROOT / "data/cpu_benchmark/processed/summary.json")
    p.add_argument("--figures", type=Path, default=ROOT / "results/cpu_benchmark/figures")
    args = p.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    return json.loads(args.summary.read_text(encoding="utf-8")), args.figures


def eligible_index(summary):
    return {(r["scenario"], r["cpu_cores"], r["num_workers"], r["batch_size"], r["sequence_length"], r["prefetch_factor"]): r
            for r in summary["configs"] if r["eligible"]}


def metric_at(rows, scenario, cpu, workers, batch=None, seq=None, pf=2, metric=None):
    image = scenario == "jpeg_augment"
    if batch is None:
        batch = 64 if image else 8
    if seq is None and not image:
        seq = 512
    if metric is None:
        metric = "samples_per_second" if image else "tokens_per_second"
    row = rows.get((scenario, cpu, workers, batch, seq, pf if workers else None))
    return row["stats"].get(metric) if row else None


def style():
    plt.rcParams.update({"figure.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "axes.labelcolor": "#26404e", "text.color": "#152e3b", "axes.edgecolor": "#6b7d85",
                         "xtick.color": "#26404e", "ytick.color": "#26404e", "legend.frameon": False})


def setup(ax, title, xlabel, ylabel, xticks):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xticks=xticks)
    ax.grid(axis="y", color="#e0e8ed", linewidth=.75)
    ax.set_axisbelow(True)


def series(ax, points, statistics, label, color, scale=1, linestyle="-", marker="o"):
    ys = [r["mean"] * scale if r else np.nan for r in statistics]
    ci = [(r["ci95_high"] - r["mean"]) * scale if r else np.nan for r in statistics]
    if any(r is not None for r in statistics):
        ax.errorbar(points, ys, yerr=ci, label=label, color=color, marker=marker, linestyle=linestyle,
                    capsize=3, elinewidth=1, markersize=4.5, linewidth=1.5)


def core_axis(ax):
    ax.axvspan(10, 16.65, color="#dce9ef", alpha=.65, zorder=0)
    ax.set_xlim(.4, 16.65)


def footer(fig, path, note):
    fig.text(.014, .022, note, ha="left", va="bottom", color="#425d6d", fontsize=8.4)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def legend(ax, **kw):
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kw)


def subtitle(fig, title, subtitle):
    fig.suptitle(title, x=.04, ha="left", y=.965, fontweight="bold", fontsize=15)
    fig.text(.04, .907, subtitle, ha="left", va="top", fontsize=9, color="#425d6d")
