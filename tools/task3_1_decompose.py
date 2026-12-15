"""Split each policy's JCT reduction vs Share at the common end of submissions."""

import argparse
from collections import defaultdict
import csv
from math import ceil, isclose
from pathlib import Path
from statistics import fmean

from task3_1_analysis import ABLATIONS, DEFAULT, MAIN, SCENARIO, check_pair, load_run, signature


def residence(row, cutoff):
    """Time in the system includes running, waiting and suspension."""
    end = row["completion_time_s"]
    arrival = end - row["jct_s"]
    if arrival >= cutoff:
        raise ValueError("A job arrived outside the common submission window")
    return min(end, cutoff) - arrival, max(0, end - cutoff)


def decompose(policy, share):
    check_pair(policy, share)
    cutoff = share.origin + 300 * share.manifest["rounds"]
    ids = sorted(share.jobs)
    a, b = policy.jobs, share.jobs
    # Positive reductions indicate savings. Harm and benefit columns are magnitudes.
    savings = {j: b[j]["jct_s"] - a[j]["jct_s"] for j in ids}
    parts = [(residence(a[j], cutoff), residence(b[j], cutoff)) for j in ids]
    before, after = (fmean(y[k] - x[k] for x, y in parts) for k in (0, 1))
    total = fmean(savings.values())
    if not isclose(total, before + after, abs_tol=1e-8):
        raise ValueError("JCT decomposition mismatch")

    def p50(rows):
        # Nearest rank, consistent with the primary P95 statistic.
        return sorted(rows[j]["jct_s"] for j in ids)[ceil(len(ids) / 2) - 1]

    # Select exclusions from inputs, never from either policy's observed completion times.
    n = ceil(len(ids) / 100)
    ordered = sorted(ids, key=lambda j: (-b[j]["reference_seconds"], j))
    keep = ordered[n:]
    trimmed = fmean(savings[j] for j in keep) if keep else None
    harm = sorted((-savings[j] for j in ids if savings[j] < 0), reverse=True)
    worst = min(ids, key=savings.get)
    best = max(ids, key=savings.get)
    p50_policy, p50_share = p50(a), p50(b)
    return dict(jobs=len(ids), cutoff_s=cutoff,
                completed_by_cutoff=sum(a[j]["completion_time_s"] <= cutoff for j in ids),
                control_completed_by_cutoff=sum(b[j]["completion_time_s"] <= cutoff for j in ids),
                mean_jct_reduction_s=total, submission_reduction_s=before, drain_reduction_s=after,
                p50_jct_s=p50_policy, control_p50_jct_s=p50_share, p50_jct_reduction_s=p50_share - p50_policy,
                trimmed_count=n, trimmed_out_jobs="|".join(ordered[:n]),
                trimmed_mean_jct_reduction_s=trimmed,
                trimmed_mean_jct_gain_pct=100 * trimmed / fmean(b[j]["jct_s"] for j in keep) if keep else None,
                largest_harm_job=worst if harm else None, largest_harm_s=max(0, -savings[worst]),
                largest_benefit_job=best if savings[best] > 0 else None, largest_benefit_s=max(0, savings[best]),
                total_harm_s=sum(harm), total_benefit_s=sum(max(0, v) for v in savings.values()),
                top5_harm_s=sum(harm[:5]), top5_harm_pct=100 * sum(harm[:5]) / sum(harm) if harm else None)


def rows(runs):
    groups = defaultdict(dict)
    fields = SCENARIO + ("seed",)
    for run in runs:
        policy = run.manifest["policy"]
        group = groups[signature(run.manifest, fields)]
        if policy not in MAIN + ABLATIONS or policy in group:
            raise ValueError(f"{run.name}: unknown or duplicate policy")
        if run.manifest["execution_policy"] != ("prop" if policy == "prop" else "share"):
            raise ValueError(f"{run.name}: unexpected sharing rule")
        group[policy] = run
    for key, group in sorted(groups.items()):
        if "share" not in group:
            raise ValueError(f"Missing Share control for {key}")
        share = group["share"]
        for name, policy in sorted(group.items()):
            if name != "share":
                yield dict(**dict(zip(fields, key)), policy=name, control="share",
                           guarded=bool(policy.guards or share.guards), **decompose(policy, share))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=DEFAULT / "runs")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    table = list(rows(load_run(p) for p in sorted(args.runs.iterdir()) if p.is_dir()))
    if not table:
        raise ValueError("No matched policy and Share runs")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "decomposition.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(f"Decomposed {len(table)} paired runs vs Share")


if __name__ == "__main__":
    main()
