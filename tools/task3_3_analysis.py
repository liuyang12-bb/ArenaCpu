"""Compare four drained replays per held-out trace window and budget."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import fmean

from task2_8_prepare import ROOT, write_json
from task3_1_analysis import SCENARIO, SOURCES, check_pair, measure, signature
from task3_1_decompose import residence
from task3_2_analysis import VERSIONS, load_experiment, paired, waiting


DEFAULT = ROOT / "results/task3_3"
CONTROLS = ("share", "host_rank", "retry_only")
POLICIES = (*CONTROLS, "joint_retry")
COMPARISONS = tuple(("joint_retry", p) for p in CONTROLS) + (("host_rank", "share"), ("retry_only", "share"))
WINDOW = ("trace_type",) + SCENARIO
KEY = WINDOW + ("seed",)
BUDGET = tuple(k for k in SCENARIO if k not in ("skip_rounds", "rounds"))
BY_POLICY = ("policy", "control", "scope")
MEANS = ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_gain_pct",
         "mean_jct_reduction_s", "p95_jct_reduction_s", "mean_queue_reduction_s",
         "p95_queue_reduction_s", "max_queue_reduction_s", "mean_initial_wait_reduction_s",
         "mean_resume_wait_reduction_s", "submission_reduction_s", "drain_reduction_s",
         "control_queued_wait_reduction_s", "control_queued_jct_reduction_s",
         "queue_worse_pct", "share_slower_over_10pct",
         "mean_jct_s", "p95_jct_s", "mean_queue_s", "p95_queue_s", "max_queue_s",
         "mean_queued_only_s", "p95_queued_only_s", "queued_pct")
MEANS += tuple("control_" + k for k in ("mean_jct_s", "p95_jct_s", "mean_queue_s",
                                        "p95_queue_s", "max_queue_s", "mean_queued_only_s",
                                        "p95_queued_only_s", "queued_pct"))


def describe(run, ids, cutoff):
    rows = [run.jobs[j] for j in ids]
    info = measure(rows) | waiting(rows)
    info.update(queued_pct=100 * info["queued"] / len(rows),
                completed_by_cutoff=sum(r["completion_time_s"] <= cutoff for r in rows))
    return info


def compare(a, b, ids, cutoff):
    result = paired(a, b, ids)
    times = [(residence(a.jobs[j], cutoff), residence(b.jobs[j], cutoff)) for j in ids]
    early, late = (fmean(y[k] - x[k] for x, y in times) for k in (0, 1))
    queued = [j for j in ids if b.jobs[j]["queue_s"] > 0]
    result.update(queued_pct=100 * result["queued"] / len(ids),
                  control_queued_pct=100 * result["control_queued"] / len(ids),
                  submission_reduction_s=early, drain_reduction_s=late,
                  control_queued_jct_reduction_s=(
                      fmean(b.jobs[j]["jct_s"] - a.jobs[j]["jct_s"] for j in queued) if queued else None),
                  zero_queue_tie=result["mean_queue_s"] == result["control_mean_queue_s"] == 0,
                  jct_p95_better_queue_no_worse=(result["jct_better_queue_no_worse"]
                                                  and result["p95_jct_reduction_s"] > 0),
                  all_three_better=result["jct_and_queue_better"] and result["p95_jct_reduction_s"] > 0)
    return result


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[signature(row, keys)].append(row)
    for key, records in sorted(groups.items()):
        yield dict(zip(keys, key)), records


def averages(rows):
    # Keep undefined conditional quantities undefined. In particular, a zero
    # baseline wait does not define a percentage gain.
    values = {}
    for field in MEANS:
        column = [r[field] for r in rows]
        values[field] = fmean(column) if None not in column else None
    return values


@lru_cache(maxsize=8)
def draws(n):
    rng = Random(3301)
    return tuple(rng.choices(range(n), k=n) for _ in range(5000))


def conditional_ci(rows):
    """Resample label assignments synchronously, treating the set of traces as fixed."""
    fields = ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_reduction_s",
              "mean_jct_reduction_s", "p95_jct_reduction_s", "mean_queue_gain_pct")
    seeds = defaultdict(list)
    for r in rows:
        seeds[r["seed"]].append(r)
    n = len(seeds)
    limits = {k + suffix: None for k in fields for suffix in ("_lo95", "_hi95")}
    if n >= 5:
        for k in fields:
            if any(r[k] is None for r in rows):
                continue
            points = [fmean(r[k] for r in seeds[s]) for s in sorted(seeds)]
            sample = sorted(fmean(points[i] for i in draw) for draw in draws(n))
            limits[k + "_lo95"], limits[k + "_hi95"] = sample[124], sample[4874]
    return limits


def window_summary(pairs):
    for group, rows in aggregate(pairs, WINDOW + BY_POLICY):
        yield dict(**group, seeds="|".join(str(r["seed"]) for r in rows), pairs=len(rows),
                   unguarded_pairs=sum(not r["guarded"] for r in rows),
                   mean_jct_wins=sum(r["mean_jct_reduction_s"] > 0 for r in rows),
                   p95_jct_wins=sum(r["p95_jct_reduction_s"] > 0 for r in rows),
                   queue_wins=sum(r["mean_queue_reduction_s"] > 0 for r in rows),
                   zero_queue_ties=sum(r["zero_queue_tie"] for r in rows),
                   queue_ties=sum(r["mean_queue_reduction_s"] == 0 for r in rows),
                   jct_queue_wins=sum(r["jct_and_queue_better"] for r in rows),
                   all_three_wins=sum(r["all_three_better"] for r in rows),
                   jct_better_queue_no_worse=sum(r["jct_better_queue_no_worse"] for r in rows),
                   jct_p95_better_queue_no_worse=sum(r["jct_p95_better_queue_no_worse"] for r in rows),
                   queue_worse=sum(r["queue_worse"] for r in rows),
                   jobs=sum(r["jobs"] for r in rows), **averages(rows), **conditional_ci(rows))


def summary(windows, pairs):
    counts = ("pairs", "unguarded_pairs", "mean_jct_wins", "p95_jct_wins", "queue_wins",
              "queue_ties", "zero_queue_ties", "jct_queue_wins", "all_three_wins", "queue_worse", "jobs",
              "jct_better_queue_no_worse", "jct_p95_better_queue_no_worse")
    matched = {signature(index, BUDGET + BY_POLICY): subgroup
               for index, subgroup in aggregate(pairs, BUDGET + BY_POLICY)}
    for group, rows in aggregate(windows, BUDGET + BY_POLICY):
        subset = matched[signature(group, BUDGET + BY_POLICY)]
        ci = conditional_ci(subset) if len({r["seeds"] for r in rows}) == 1 else conditional_ci([])
        totals = {k: sum(r[k] for r in rows) for k in counts}
        yield dict(**group, windows=len(rows), traces="|".join(r["trace_type"] for r in rows),
                   **totals, **averages(rows), **ci,
                   min_window_mean_jct_gain_pct=min(r["mean_jct_gain_pct"] for r in rows),
                   max_window_mean_jct_gain_pct=max(r["mean_jct_gain_pct"] for r in rows),
                   windows_jct_better=sum(r["mean_jct_gain_pct"] > 0 for r in rows),
                   windows_p95_better=sum(r["p95_jct_gain_pct"] > 0 for r in rows),
                   windows_queue_better=sum(r["mean_queue_reduction_s"] > 0 for r in rows),
                   windows_all_three_better=sum(r["mean_jct_gain_pct"] > 0 and r["p95_jct_gain_pct"] > 0
                                                and r["mean_queue_reduction_s"] > 0 for r in rows))


def execution_stats(run):
    metrics = run.metrics
    lookups = metrics["gpu_rounds_by_lookup"]
    retry, alloc = metrics.get("retry", {}), metrics.get("allocation", {})
    return dict(run=run.name, swap_exceptions=run.guards, total_rounds=metrics["rounds"],
                wall_s=run.manifest["wall_seconds"], schedule_total_wall_s=metrics["schedule_total_wall_s"],
                fallback_gpu_rounds_pct=100 * lookups.get("native_fallback", 0) / sum(lookups.values()),
                protected_trials=metrics.get("protection", {}).get("protected_trials", 0),
                retry_attempts=retry.get("attempts", 0), accepted_arrivals=retry.get("accepted_arrivals", 0),
                accepted_restarts=retry.get("accepted_restarts", 0), changed_contracts=alloc.get("changed_contracts", 0),
                allocation_wall_s=alloc.get("allocation_wall_s", 0))


def validate(runs):
    """Only the trace fingerprint can vary among the pinned Task 3.1 sources."""
    groups = defaultdict(dict)
    versions = {key: defaultdict(list) for key in VERSIONS + ("task33_sha256",)}
    sources, traces = None, {}
    for run in runs:
        m = run.manifest
        policy, trace = m["policy"], m["trace_type"]
        if m["execution_policy"] != "share" or policy not in POLICIES:
            raise ValueError(f"{run.name}: invalid policy or execution rule")
        key = signature(m, KEY)
        if policy in groups[key]:
            raise ValueError(f"{run.name}: duplicate policy in scenario")
        pins = {k: m[k] for k in SOURCES if k != "trace_sha256"}
        if sources is not None and sources != pins:
            raise ValueError("Different simulator sources across trace windows")
        sources = pins
        fingerprint = dict(trace_sha256=m["trace_sha256"], trace_filename=m["trace_filename"],
                           origin_s=run.origin - 300 * m["skip_rounds"])
        if trace in traces and traces[trace] != fingerprint:
            raise ValueError(f"{run.name}: inconsistent trace fingerprint or clock")
        traces[trace] = fingerprint
        for field in versions:
            if field in m:
                versions[field][str(m[field])].append(run.name)
        if groups[key]:
            check_pair(run, next(iter(groups[key].values())))
        groups[key][policy] = run
    if not groups:
        raise ValueError("No completed runs")
    for key, group in groups.items():
        if group.keys() != set(POLICIES):
            raise ValueError(f"{key}: missing matched controls or candidate {set(POLICIES) - group.keys()}")
    for trace in traces:
        windows = sorted({(m["skip_rounds"], m["skip_rounds"] + m["rounds"])
                          for g in groups.values() for m in (g["share"].manifest,) if m["trace_type"] == trace})
        if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
            raise ValueError(f"{trace}: overlapping trace windows")
    return groups, sources, traces, versions


def analyze(runs):
    groups, pins, traces, versions = validate(runs)
    run_rows, pairs, joint = [], [], []
    for key, group in sorted(groups.items()):
        scenario = dict(zip(KEY, key))
        ref = group["share"]
        n = scenario["rounds"]
        cutoff = ref.origin + 300 * n
        for scope, lo, hi in (("all", 0, n), ("middle", n // 4, n - n // 4)):
            ids = sorted(j for j, r in ref.jobs.items() if lo <= r["arrive_round"] < hi)
            if not ids:
                raise ValueError(f"{scenario}: empty {scope} cohort")
            labels = dict(**scenario, scope=scope, cohort_start=lo, cohort_end_exclusive=hi)
            for policy in POLICIES:
                run = group[policy]
                run_rows.append(dict(**labels, policy=policy, **execution_stats(run), **describe(run, ids, cutoff)))
            results = {}
            for policy, control in COMPARISONS:
                a, b = group[policy], group[control]
                result = compare(a, b, ids, cutoff)
                if policy == "joint_retry":
                    results[control] = result
                pairs.append(dict(**labels, policy=policy, control=control, guarded=bool(a.guards or b.guards),
                                  **result))
            joint.append(dict(**labels, jobs=len(ids), guarded=any(r.guards for r in group.values()),
                              beats_both=all(results[k]["jct_and_queue_better"] for k in ("share", "host_rank")),
                              beats_both_three_metrics=all(results[k]["all_three_better"] for k in ("share", "host_rank")),
                              beats_all_controls=all(r["jct_and_queue_better"] for r in results.values()),
                              beats_all_controls_three_metrics=all(r["all_three_better"] for r in results.values())))
    by_window = list(window_summary(pairs))
    audit = dict(runs=sum(len(g) for g in groups.values()), groups=len(groups), traces=traces,
                 pinned_sources=pins, versions=versions, mixed_versions=[k for k in versions if len(versions[k]) > 1],
                 scopes="All jobs or arrivals in [rounds//4, rounds - rounds//4) relative to the window. "
                        "Follow both cohorts through drain. Execution overhead and resource counters are run-wide.",
                 wins="Positive reductions and gains favor policy. Strict joint win requires smaller mean JCT and "
                      "mean queue. All-three win additionally requires smaller P95 JCT. Both controls means Share "
                      "and Host-Rank. All controls includes Retry-Only. Tied zero queues are never strict wins.",
                 aggregation="First average over paired seeds, then give each trace window equal weight. Count wins "
                             "and total job comparisons before averaging. A blank relative gain denotes at least "
                             "one zero baseline. Queued-only metrics are conditional on a positive wait per policy.",
                 intervals="Nearest-rank 95% percentile bootstrap over matched label seeds, 5000 draws, RNG 3301. "
                           "Fixed trace windows, repeated labels only. Require >=5 identical seed IDs in all "
                           "contributing windows. No inference over future traces or independent jobs.")
    return dict(runs=run_rows, pairs=pairs, joint=joint, window_summary=by_window,
                summary=list(summary(by_window, pairs))), audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=DEFAULT / "runs")
    p.add_argument("--out", type=Path, default=DEFAULT)
    args = p.parse_args()
    runs, _ = load_experiment(args.runs, archive=None)
    tables, audit = analyze(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    write_json(args.out / "analysis.json", audit)
    print(f"Validated {audit['runs']} new runs in {audit['groups']} matched scenarios")
    if audit["mixed_versions"]:
        print("Review mixed versions in analysis.json", audit["mixed_versions"])


if __name__ == "__main__":
    main()
