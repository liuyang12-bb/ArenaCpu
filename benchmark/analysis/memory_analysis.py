"""Compare sampled process-tree memory under controlled loader settings."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark.analysis.figures import (COLORS, SCENARIOS, WORKERS, eligible_index, footer, inputs,
                                         legend, metric_at, series, setup, style, subtitle)


def main():
    summary, out = inputs(__doc__)
    style()
    rows = eligible_index(summary)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    fig.subplots_adjust(left=.064, right=.98, top=.77, bottom=.19, wspace=.33)
    subtitle(fig, "Loader workers and host memory", "Four physical cores. Batch 64 images or 8 sequences of 512 tokens.")
    for (scenario, display), ax in zip(SCENARIOS.items(), axes, strict=True):
        setup(ax, display, "Workers", "Sampled peak memory (MB)", WORKERS)
        for metric, color, label in (("peak_memory_mb", COLORS[0], "Sum RSS"),
                                      ("peak_private_commit_mb", COLORS[1], "Private commit")):
            for pf in ((2, 4) if scenario == "jpeg_augment" else (2,)):
                series(ax, WORKERS, [metric_at(rows, scenario, 4, w, pf=pf, metric=metric) for w in WORKERS],
                       f"{label}, prefetch {pf}", color, linestyle="-" if pf == 2 else "--",
                       marker="o" if pf == 2 else "^")
        legend(ax, fontsize=8)
    footer(fig, out / "worker_memory.png",
           "Mean and 95% t interval. Zero workers have no prefetch. RSS sums can count shared pages more than once.")


if __name__ == "__main__":
    main()
