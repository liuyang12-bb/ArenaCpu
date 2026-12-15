"""Pair seven fully drained Philly replays per budget and label seed."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from task2_8_prepare import read_json, write_json
from task3_1_analysis import INPUTS, SOURCES, check_pair, signature
from task3_2_analysis import load_experiment
from task3_3_analysis import (BY_POLICY, KEY, WINDOW, aggregate, compare, describe,
                             execution_stats, window_summary)
from task3_3_load import write_csv


NEW = ("admit", "recover", "combined")
POLICIES = ("share", "host_rank", "retry_only", "joint_retry", *NEW)
COMPARISONS = (tuple((p, "share") for p in POLICIES[1:])
               + tuple((p, "joint_retry") for p in NEW)
               + tuple(("combined", c) for c in ("host_rank", "retry_only", "admit", "recover")))
EXTRA = ("mean_run_s", "control_mean_run_s", "mean_run_reduction_s", "run_speed_gain_pct",
         "faster_pct", "equal_pct", "slower_pct", "queue_better_jct_worse_pct",
         "vs_share_slower_over_10pct", "control_vs_share_slower_over_10pct", "slower_reduction_vs_share_pp")
RANGES = ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_reduction_s",
          "share_slower_over_10pct", "slower_reduction_vs_share_pp")


def load_runs(path):
    runs, _ = load_experiment(path, archive=None)
    for run in runs:
        m = run.manifest
        log = path / run.name / "rejections.json"
        if not m.get("final_state_sha256") or not log.is_file():
            raise ValueError(f"{run.name}: missing final-state check or rejection log")
        rejected = read_json(log)
        if not isinstance(rejected, list) or len(rejected) != m.get("invalid_candidates"):
            raise ValueError(f"{run.name}: mismatched final-state rejection count")
    return runs


def validate(runs):
    groups = defaultdict(dict)
    sources, versions, workloads = None, defaultdict(set), {}
    fixed = tuple(k for k in INPUTS if k != "template")
    for run in runs:
        m = run.manifest
        key, p = signature(m, KEY), m["policy"]
        if (m["trace_type"] != "philly" or m["execution_policy"] != "share"
                or p not in POLICIES or p in groups[key]):
            raise ValueError(f"{run.name}: unexpected trace, execution rule or duplicate/unknown policy")
        pins = {k: m[k] for k in SOURCES + ("rounds", "skip_rounds")}
        pins.update(origin_s=run.origin, trace_filename=m.get("trace_filename"),
                    final_state_sha256=m.get("final_state_sha256"))
        if sources is not None and sources != pins:
            raise ValueError("Different simulator sources, guard, trace window or clock")
        sources = pins
        for field, value in m.items():
            if field.endswith("_sha256") and field not in pins and value is not None:
                versions[field].add(value)
        group = groups[key]
        if group:
            check_pair(run, next(iter(group.values())))
        else:
            window = signature(m, WINDOW)
            jobs = {j: signature(r, fixed) for j, r in run.jobs.items()}
            if workloads.setdefault(window, jobs) != jobs:
                raise ValueError(f"{run.name}: different trace jobs or reference work across seeds")
        group[p] = run
    if not groups:
        raise ValueError("No completed replays")
    for key, group in groups.items():
        missing = set(POLICIES) - group.keys()
        if missing:
            raise ValueError(f"{key}: missing policies {sorted(missing)}")
    return groups, sources, {k: sorted(v) for k, v in versions.items()}


def scopes(jobs):
    groups = defaultdict(list)
    for j in sorted(jobs):
        n = jobs[j]["requested_gpus"]
        if n not in (1, 2, 4, 8, 16):
            raise ValueError(f"Unknown initial GPU request for {j}")
        for scope in ("all", "1-4" if n <= 4 else "8-16", str(n)):
            groups[scope].append(j)
    return groups.items()


def compare_group(group, ids, cutoff):
    # Keep a common Share denominator for the fraction harmed. Pairwise counts
    # from compare() instead use the control of this particular comparison.
    slower = {"share": 0.}
    for policy, control in COMPARISONS:
        a, b = group[policy], group[control]
        d = compare(a, b, ids, cutoff)
        if control == "share":
            slower[policy] = d["share_slower_over_10pct"]
        x, y = (d[p + "mean_jct_s"] - d[p + "mean_queue_s"] for p in ("", "control_"))
        count = sum(a.jobs[j]["queue_s"] < b.jobs[j]["queue_s"]
                    and a.jobs[j]["jct_s"] > b.jobs[j]["jct_s"] for j in ids)
        d.update(policy=policy, control=control, guarded=bool(a.guards or b.guards),
                 mean_run_s=x, control_mean_run_s=y, mean_run_reduction_s=y - x,
                 run_speed_gain_pct=100 * (y / x - 1), queue_better_jct_worse=count,
                 vs_share_slower_over_10pct=slower[policy],
                 control_vs_share_slower_over_10pct=slower[control],
                 slower_reduction_vs_share_pp=slower[control] - slower[policy])
        for field in ("faster", "equal", "slower", "queue_better_jct_worse"):
            d[field + "_pct"] = 100 * d[field] / len(ids)
        yield d


def summarize(pairs):
    keys = WINDOW + BY_POLICY
    for key, group in aggregate(pairs, keys):
        if len({r["seed"] for r in group}) != len(group) or len({r["jobs"] for r in group}) != 1:
            raise ValueError(f"{key}: duplicate seed or different cohort size")
        row, = window_summary(group)
        row.update(jobs_per_seed=group[0]["jobs"],
                   slower_over_10pct=sum(r["slower_over_10pct"] for r in group),
                   queue_better_jct_worse=sum(r["queue_better_jct_worse"] for r in group),
                   mean_run_wins=sum(r["mean_run_reduction_s"] > 0 for r in group),
                   fewer_slow_vs_share_wins=sum(r["slower_reduction_vs_share_pp"] > 0 for r in group))
        for field in EXTRA:
            row[field] = fmean(r[field] for r in group)
        for field in RANGES:
            row["min_" + field] = min(r[field] for r in group)
            row["max_" + field] = max(r[field] for r in group)
        yield row


def overhead(rows):
    for key, group in aggregate(rows, WINDOW + ("policy",)):
        row = dict(**key, runs=len(group), seeds="|".join(str(r["seed"]) for r in group),
                   guarded_runs=sum(r["swap_exceptions"] > 0 for r in group))
        for field in ("wall_s", "schedule_total_wall_s", "schedule_mean_wall_s", "allocation_wall_s",
                      "total_rounds", "fallback_gpu_rounds_pct", "protected_trials", "retry_attempts",
                      "accepted_arrivals", "accepted_restarts", "changed_contracts"):
            row[field] = fmean(r[field] for r in group)
        for field in ("swap_exceptions", "invalid_candidates"):
            values = [r[field] for r in group]
            row["total_" + field] = None if None in values else sum(values)
        yield row


def analyze(runs):
    groups, pins, versions = validate(runs)
    run_rows, pairs = [], []
    for key, group in sorted(groups.items()):
        labels = dict(zip(KEY, key))
        ref = group["share"]
        cutoff = ref.origin + 300 * labels["rounds"]
        for p in POLICIES:
            r = group[p]
            stats = execution_stats(r)
            stats.update(schedule_mean_wall_s=r.metrics.get(
                "schedule_mean_wall_s", stats["schedule_total_wall_s"] / stats["total_rounds"]),
                invalid_candidates=r.manifest.get("invalid_candidates"))
            run_rows.append(dict(**labels, policy=p, **stats, **describe(r, sorted(ref.jobs), cutoff)))
        for scope, ids in scopes(ref.jobs):
            pairs.extend(dict(**labels, scope=scope, **d) for d in compare_group(group, ids, cutoff))
    audit = dict(runs=len(run_rows), groups=len(groups), pinned_sources=pins, versions=versions,
                 mixed_versions=[k for k, v in versions.items() if len(v) > 1],
                 cohorts="All jobs, original GPU request bands and individual counts, followed through drain. "
                         "Scopes overlap. Each budget is separate. Seeds repeat the same workload.",
                 metrics="Equal weight per paired seed. Nearest-rank P95. Positive gains favor policy. "
                         "Blank gains have a zero denominator. Counts sum over repeated seed comparisons. "
                         "CI columns are the Task 3.3 paired label bootstrap for at least 5 seeds.",
                 slowdown="share_slower_over_10pct is the percentage with JCT >1.10 times this row's control. "
                          "vs_share fields always compare to Arena-Share. The reduction is in percentage points.",
                 speed="Run seconds are JCT minus all waits, including reconfiguration cost in running time. "
                       "Speed gain compares identical cohort work per summed run second, not measured GPU rates.",
                 overhead="Run-wide wall seconds include quiet rounds. Overhead reports seed means except "
                          "explicit counts and totals. Swap exceptions define guarded pairs. Final-state "
                          "candidate rejections are tracked separately.")
    return dict(runs=run_rows, overhead=list(overhead(run_rows)), pairs=pairs, summary=list(summarize(pairs))), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables, audit = analyze(load_runs(args.runs))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.out / (name + ".csv"), rows)
    write_json(args.out / "analysis.json", audit)
    print(audit["runs"], "validated runs in", audit["groups"], "seven-policy groups")
    if audit["mixed_versions"]:
        print("Review mixed versions in analysis.json", audit["mixed_versions"])


if __name__ == "__main__":
    main()
