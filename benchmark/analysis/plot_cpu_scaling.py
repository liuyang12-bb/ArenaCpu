"""Render repeated CPU scaling measurements and topology/worker heatmaps."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from benchmark.analysis.figures import (COLORS, CPUS, SCENARIOS, WORKERS, core_axis, eligible_index, footer,
                                         inputs, legend, metric_at, series, setup, style, subtitle)


def core_charts(rows, out):
    for scenario, title in SCENARIOS.items():
        image = scenario == "jpeg_augment"
        lengths = [None] if image else [512, 1024]
        fig, axes = plt.subplots(1, len(lengths), figsize=(7.2 if image else 11.8, 4.4), squeeze=False)
        fig.subplots_adjust(left=.095, right=.98, bottom=.20, top=.77, wspace=.27)
        subtitle(fig, title + " throughput by CPU allocation",
                 "Batch 64 images" if image else "Batch 8 sequences per scenario")
        for ax, seq in zip(axes[0], lengths, strict=True):
            setup(ax, "JPEG augmentation" if image else f"{seq:,} tokens per sequence", "CPU affinity width",
                  "Images / s" if image else "Million tokens / s", CPUS)
            core_axis(ax)
            for worker, color in zip(WORKERS, COLORS, strict=True):
                series(ax, CPUS, [metric_at(rows, scenario, c, worker, seq=seq) for c in CPUS],
                       f"{worker} workers", color, 1 if image else 1e-6)
            legend(ax, fontsize=8, ncols=2)
        footer(fig, out / (scenario + "_cpu_scaling.png"),
               "Mean and 95% t interval. Prefetch is 2 with workers. Shading marks SMT (12 and 16 logical threads).")


def heatmaps(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.85))
    fig.subplots_adjust(left=.083, right=.946, top=.74, bottom=.17, wspace=.47)
    subtitle(fig, "CPU affinity and worker count",
             "Batch 64 images or 8 sequences of 512 tokens. Each panel has its own throughput scale.")
    for (scenario, title), ax in zip(SCENARIOS.items(), axes, strict=True):
        image = scenario == "jpeg_augment"
        scale = 1 if image else 1e-3
        stats = [[metric_at(rows, scenario, c, w) for w in WORKERS] for c in CPUS]
        means = np.array([[r["mean"] * scale if r else np.nan for r in row] for row in stats])
        finite = means[np.isfinite(means)]
        norm = Normalize(vmin=0, vmax=max(finite) if finite.size else 1)
        cmap = matplotlib.colormaps["Blues"].with_extremes(bad="#eceff1")
        im = ax.imshow(means, aspect="auto", cmap=cmap, norm=norm)
        ax.set_xticks(range(len(WORKERS)), WORKERS)
        ax.set_yticks(range(len(CPUS)), [str(c) if c <= 8 else f"{c} (SMT)" for c in CPUS])
        ax.set(xlabel="Workers", ylabel="Affinity width" if image else "", title=title)
        ax.axhline(4.5, linewidth=1.2, color="#253746")
        for i, row in enumerate(stats):
            for j, r in enumerate(row):
                label = "–" if r is None else f"{r['mean']*scale:.0f}\n±{(r['ci95_high']-r['mean'])*scale:.0f}"
                ax.text(j, i, label, ha="center", va="center", fontsize=7.0,
                        color="white" if r and norm(means[i, j]) >= .63 else "#182e39")
        fig.colorbar(im, ax=ax, pad=.025, shrink=.96, label="Images / s" if image else "Thousand tokens / s")
    footer(fig, out / "cpu_worker_heatmaps.png", "Cell labels show mean ± 95% t interval half-width. Prefetch is 2 with workers. Grey cells have fewer than five valid repeats.")


def main():
    summary, out = inputs(__doc__)
    style()
    rows = eligible_index(summary)
    core_charts(rows, out)
    heatmaps(rows, out)


if __name__ == "__main__":
    main()
