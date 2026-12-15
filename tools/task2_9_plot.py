"""Plot the paired JCT comparisons and their within-window seed variability."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from task2_8_prepare import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = read_json(args.summary)
    fig, panels = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    colors = {3: "#9B4C34", 6: "#246A8D"}
    for ax, cpu in zip(panels, (3, 6), strict=True):
        for percent in (0, 20, 50, 80):
            group = f"c{cpu}_mix{percent}"
            rows = [result for key, result in results["comparisons"].items()
                    if len(key.split("_")) == 3 and key.startswith(group + "_") and result["all"]]
            means = results["aggregate"].get(group)
            if not rows or not means:
                continue
            offsets = {1: [0], 2: [-1.25, 1.25], 3: [-2.5, 0, 2.5]}[len(rows)]
            ax.scatter([percent + offset for offset in offsets], [r["all"]["relative_percent"] for r in rows],
                       color=colors[cpu], alpha=.45, s=28, zorder=3)
            ax.errorbar(percent, means["mean_improvement_percent"],
                        yerr=means["95pct_t_interval_half_width_percent"], color=colors[cpu],
                        marker="D", markersize=4, capsize=4, zorder=4)
        ax.axhline(0, linewidth=1, color="#62676B")
        ax.set_title(f"{cpu} CPU cores + 62.5 GB per GPU")
        ax.set(xticks=[0, 20, 50, 80], xlabel="Jobs assigned sensitive profiles (%)", xlim=(-7, 87))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9DFE4", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    panels[0].set_ylabel("Average JCT improvement vs. Arena-Prop (%)")
    low = min(ax.get_ylim()[0] for ax in panels)
    high = max(ax.get_ylim()[1] for ax in panels)
    for ax in panels:
        ax.set_ylim(low, high)
    fig.suptitle("Arena-Share on semi-synthetic Philly workloads", x=.07, ha="left", fontsize=14)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)


if __name__ == "__main__":
    main()
