"""Plot throughput, CPU cost and image batching against worker count."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark.analysis.figures import (COLORS, SCENARIOS, WORKERS, eligible_index, footer, inputs,
                                         legend, metric_at, series, setup, style, subtitle)


def worker_grid(rows, out, field, title, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.35))
    fig.subplots_adjust(left=.068, right=.98, top=.77, bottom=.18, wspace=.37)
    subtitle(fig, title, "Controlled slice with 64 images per batch or 8 sequences of 512 tokens per batch.")
    for (scenario, display), ax in zip(SCENARIOS.items(), axes, strict=True):
        image = scenario == "jpeg_augment"
        scale = 1e6 if field else (1 if image else 1e-6)
        ylabel = ("CPU µs / image" if image else "CPU µs / sequence") if field else ("Images / s" if image else "Million tokens / s")
        setup(ax, display, "Workers", ylabel, WORKERS)
        for cpu, color in zip((1, 4, 8), COLORS[:3], strict=True):
            series(ax, WORKERS, [metric_at(rows, scenario, cpu, w, metric=field) for w in WORKERS],
                   f"{cpu} physical cores", color, scale)
        legend(ax, fontsize=8)
    footer(fig, out / output, "Mean and 95% t interval. Prefetch is 2 when workers > 0. Image and sequence costs use different sample units.")


def token_cost(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.35))
    fig.subplots_adjust(left=.085, right=.98, top=.77, bottom=.29, wspace=.32)
    subtitle(fig, "CPU cost per GPT token", "Batch 8 sequences. Solid lines use 512 tokens and dashed lines use 1,024.")
    for ax, scenario in zip(axes, ("gpt_online", "gpt_preprocessed"), strict=True):
        setup(ax, SCENARIOS[scenario], "Workers", "CPU µs / token", WORKERS)
        for cpu, color in zip((1, 4, 8), COLORS[:3], strict=True):
            for seq, line in ((512, "-"), (1024, "--")):
                series(ax, WORKERS, [metric_at(rows, scenario, cpu, w, seq=seq, metric="cpu_seconds_per_token") for w in WORKERS],
                       f"{cpu} {'core' if cpu == 1 else 'cores'} / {seq:,}", color, 1e6, line)
    handles, names = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.5, .087), fontsize=8.5, ncols=3)
    footer(fig, out / "gpt_cpu_cost_per_token.png", "Mean and 95% t interval. CPU time sums the parent and all loader workers.")


def image_batch(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.35))
    fig.subplots_adjust(left=.09, right=.98, top=.77, bottom=.18, wspace=.30)
    subtitle(fig, "Wide-ResNet JPEG batching", "Each curve holds batch size, affinity and prefetch fixed.")
    for ax, cpu in zip(axes, (4, 8), strict=True):
        setup(ax, f"{cpu} physical cores", "Workers", "Images / s", WORKERS)
        for batch, color in zip((32, 64, 128), COLORS[:3], strict=True):
            series(ax, WORKERS, [metric_at(rows, "jpeg_augment", cpu, w, batch=batch) for w in WORKERS],
                   f"Batch {batch}", color)
        legend(ax, fontsize=8)
    footer(fig, out / "wide_resnet_batch_size.png", "Mean and 95% t interval. Prefetch is 2 when workers > 0.")


def main():
    summary, out = inputs(__doc__)
    style()
    rows = eligible_index(summary)
    worker_grid(rows, out, None, "Throughput by number of workers", "throughput_by_workers.png")
    worker_grid(rows, out, "cpu_seconds_per_sample", "CPU processing cost by number of workers", "cpu_cost_per_sample.png")
    token_cost(rows, out)
    image_batch(rows, out)


if __name__ == "__main__":
    main()
