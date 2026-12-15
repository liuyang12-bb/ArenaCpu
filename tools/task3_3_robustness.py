"""Input-only sensitivity checks for Philly, 6 cores/GPU, Joint-Retry vs Share.

Build each cohort on the full input before filtering. The two exclusions are
independent. Exact initial requests do not guarantee exact runtime lookups.
"""
import argparse
from math import ceil
from pathlib import Path
from statistics import fmean

from task3_1_analysis import check_pair
from task3_2_analysis import paired
from task3_3_analysis import DEFAULT, aggregate
from task3_3_load import write_csv
from task3_3_matrix import SEEDS
from task3_3_scenarios import cohorts, load_cell


def subsets(jobs, ids):
    yield "original", ids
    yield "exact_request", [j for j in ids if jobs[j]["reference_source"] == "requested_official_exact"]
    # Follow task3_1_decompose's rounding and deterministic tie-breaking within each slice.
    ranked = sorted(ids, key=lambda j: (-jobs[j]["reference_seconds"], j))
    yield "trim_longest_1pct", ranked[ceil(len(ids) / 100):]


def comparisons(root):
    for seed in SEEDS:
        a, b = (load_cell(root, "philly", 6, seed, p) for p in ("joint_retry", "share"))
        check_pair(a, b)
        if any(r.manifest["execution_policy"] != "share" for r in (a, b)):
            raise ValueError("Unexpected execution policy")
        for (factor, level), ids in cohorts(b.jobs, cross=True).items():
            for subset, keep in subsets(b.jobs, ids):
                if not keep:
                    raise ValueError(f"Empty {factor}/{level}/{subset} for seed {seed}")
                yield dict(factor=factor, level=level, subset=subset, seed=seed,
                           original_jobs=len(ids), **paired(a, b, keep))


def summarize(rows):
    for key, group in aggregate(rows, ("factor", "level", "subset")):
        group.sort(key=lambda r: r["seed"])
        if tuple(r["seed"] for r in group) != SEEDS:
            raise ValueError(f"Missing or duplicate seeds for {key}")
        counts = [r["jobs"] for r in group]
        row = dict(scenario="philly", cpu=6, policy="joint_retry", control="share", **key,
                   seeds="|".join(map(str, SEEDS)), pairs=len(group),
                   original_mean_jobs=fmean(r["original_jobs"] for r in group),
                   mean_jobs=fmean(counts), min_jobs=min(counts), max_jobs=max(counts),
                   jobs_by_seed="|".join(map(str, counts)),
                   share_slower_over_10pct=fmean(r["share_slower_over_10pct"] for r in group))
        for metric in ("mean_jct", "p95_jct"):
            field = metric + "_gain_pct"
            gains = [r[field] for r in group]
            for name in (metric + "_s", "control_" + metric + "_s", field):
                row[name] = fmean(r[name] for r in group)
            row["min_" + field], row["max_" + field] = min(gains), max(gains)
            row[field + "_by_seed"] = "|".join(map(str, gains))
            row[metric + "_wins"] = sum(v > 0 for v in gains)
            row[metric + "_ties"] = gains.count(0)
            row[metric + "_losses"] = sum(v < 0 for v in gains)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT.parent)
    parser.add_argument("--out", type=Path, default=DEFAULT / "scenarios")
    args = parser.parse_args()
    rows = list(summarize(comparisons(args.results)))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "robustness.csv", rows)
    print(len(rows), "Philly sensitivity comparisons across", len(SEEDS), "paired seeds")


if __name__ == "__main__":
    main()
