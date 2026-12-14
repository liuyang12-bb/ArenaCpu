"""Plot experimental CPU scaling, resource sensitivity and recoverable progress."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from task2_8_prepare import DATA, ROOT, read_json

RESULTS = ROOT / "results/task2_8"
BLUE, TEAL, GOLD = "#1e55a6", "#00877d", "#cb7c27"
DISPLAY = {"resnet18": "ResNet18", "resnet50": "ResNet50", "shufflenet": "ShuffleNet V2"}
LABELS = {"fcfs/original": "Original", "fcfs/mix20": "Mix20", "fcfs/mix40": "Mix40", "crius/mix40": "Mix40\nCrius",
          "fcfs/burst": "Burst", "fcfs/dense_burst": "Dense burst"}


def save(fig, path):
    fig.savefig(path, dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def profile_plot(catalog, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.45), sharey=True, layout="constrained")
    cores = catalog["cpu_cores"]
    for ax, (name, label) in zip(axes, DISPLAY.items(), strict=True):
        profile = catalog["profiles"][name]
        for memory, color in [(62.5, BLUE), (125, TEAL)]:
            i = catalog["host_memory_gb"].index(memory)
            points = [row[i] / profile["peak_speedup"] * 100 for row in profile["normalized_throughput"]]
            ax.plot(cores, points, marker="o", ms=4, color=color, lw=1.8, label=f"{memory:g} GB")
        ax.set_title(label, fontweight="bold")
        ax.set_xticks([1, 3, 6, 9, 12, 24])
        ax.set_xlabel("CPU cores per job")
        ax.set_ylim(0, 106)
        ax.grid(axis="y", alpha=.23)
    axes[0].set_ylabel("Own reference training rate (%)")
    axes[-1].legend(frameon=False, loc="lower right")
    fig.suptitle("Synergy training profiles on one V100")
    save(fig, out / "synergy_profiles.png")


def replay_plot(replay, out):
    records = [replay["scenarios"][name]["primary_cpu_ram"] for name in LABELS]
    cores, ram = (records[0][x] for x in ("cpu_cores_per_gpu", "memory_gb_per_gpu"))
    exposure = [100 * r["affected_allocated_gpu_round_fraction"] for r in records]
    loss = [100 * r["gpu_weighted_reference_progress_loss"] for r in records]
    gains = [100 * r["gpu_weighted_progress_recoverable"] for r in records]
    strict = [100 * r.get("occupied_slices_joint_recoverable_gpu_rounds", 0) / replay["scenarios"][name]["native_and_placement"]["gpu_rounds"]
              for name, r in zip(LABELS, records, strict=True)]
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4), layout="constrained")
    x = np.arange(len(records))
    axes[0].bar(x, exposure, color=BLUE)
    axes[0].set_ylabel("Affected allocated GPU-rounds (%)")
    axes[0].set_title("Exposure to per-job slowdown", fontweight="bold")
    axes[1].bar(x - .22, loss, width=.22, label="Fair-share loss", color=GOLD)
    axes[1].bar(x, gains, width=.22, label="Recoverable with node slack", color=TEAL)
    axes[1].bar(x + .22, strict, width=.22, label="Recoverable using occupied slices", color=BLUE)
    axes[1].set_ylabel("GPU-weighted reference progress (pp)")
    axes[1].set_title("Fixed-placement headroom", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x, LABELS.values(), fontsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.23)
    fig.suptitle(f"Host replay at {cores:g} CPU cores and {ram:g} GB per GPU")
    save(fig, out / "host_replay.png")


def loader_plot(cpu, out):
    order = {"solo_2c_pf2": "One loader\n2 cores\nPF2", "pair_2c_pf2": "Two loaders\n2 shared cores\nPF2",
             "pair_4c_pf2": "Two loaders\n4 shared cores\nPF2",
             "pair_4c_split_pf2": "Two loaders\n2+2 split cores\nPF2",
             "pair_4c_pf1": "Two loaders\n4 shared cores\nPF1"}
    data = cpu["configs"]
    values = [data[name]["aggregate_images_per_s"] for name in order]
    means = [x["mean"] for x in values]
    errors = [x["ci95_high"] - x["mean"] for x in values]
    ring = [data[name]["distinct_nominal_queue_bytes"] / 2**20 for name in order]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    axes[0].bar(x, means, yerr=errors, color=TEAL, capsize=4)
    axes[0].set_ylabel("Aggregate images/s (95% t interval)")
    axes[0].set_title("Measured JPEG pipeline throughput", fontweight="bold")
    axes[1].bar(x, ring, color=BLUE)
    axes[1].axhline(256, color=GOLD, linestyle="--", label="256 MiB buffer budget")
    axes[1].set_ylim(0, 345)
    axes[1].set_ylabel("Distinct allocated queue capacity (MiB)")
    axes[1].set_title("Prefetch memory capacity", fontweight="bold")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xticks(x, order.values(), fontsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.23)
    fig.suptitle("Local 224×224 CPU-only benchmark")
    save(fig, out / "cpu_loaders.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=RESULTS)
    args = parser.parse_args()
    out = args.runs / "figures"
    out.mkdir(parents=True, exist_ok=True)
    profile_plot(read_json(args.inputs / "synergy_profiles.json"), out)
    replay_plot(read_json(args.runs / "host_replay.json"), out)
    loader_plot(read_json(args.runs / "cpu/summary.json"), out)


if __name__ == "__main__":
    main()
