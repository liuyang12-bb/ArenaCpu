"""Paired, all-completion analysis for Task 3.2 active resource allocation."""

import argparse
from collections import defaultdict
import csv
from math import ceil
from pathlib import Path
from statistics import fmean

from task2_8_prepare import ROOT, read_json, write_json
from task3_1_analysis import (SCENARIO, SOURCES, check_pair, compare, load_run, measure,
                             scopes, signature)
from task3_1_decompose import decompose


DEFAULT = ROOT / "results/task3_2"
ARCHIVE = ROOT / "results/task3_1/runs"
KEY = SCENARIO + ("seed",)
PRIMARY = ("host_rank", "share")
CONTROLS = PRIMARY + ("prop",)
ABLATIONS = (("joint_queue", "joint"), ("joint_queue", "queue_only"), ("joint", "cpu_only"),
             ("joint_retry", "joint_queue"), ("joint_retry", "joint"), ("joint_retry", "retry_only"),
             ("retry_only", "queue_only"), ("reserve_retry", "joint_retry"), ("reserve_retry", "retry_only"))
VERSIONS = ("launcher_sha256", "policy_sha256", "diagnostic_sha256", "allocator_sha256",
            "task32_sha256", "retry_sha256", "reserve_sha256", "min_rate_ratio")


def load_experiment(runs, archive=ARCHIVE):
    """Prefer explicit controls and never borrow a control from another budget or seed."""
    new = [load_run(p) for p in sorted(runs.iterdir()) if p.is_dir()]
    if not new:
        raise ValueError(f"No Task 3.2 runs under {runs}")
    for run in new:
        path = runs / run.name / "policy.json"
        if path.is_file():
            data = read_json(path)
            run.metrics["allocation"] = data.get("allocation", {})
            run.metrics["protection"] = data.get("protection", {})
            run.metrics["retry"] = data.get("retry", {})
    needed = {(signature(r.manifest, KEY), p) for r in new for p in CONTROLS}
    needed -= {(signature(r.manifest, KEY), r.manifest["policy"]) for r in new}
    old = []
    if archive:
        for path in sorted(archive.glob("*/run.json")):
            meta = read_json(path)
            if (signature(meta, KEY), meta["policy"]) in needed:
                old.append(load_run(path.parent))
    return new, old


def waiting(rows):
    """Start delay plus subsequent waiting, including waiting after suspension."""
    wait = sorted(r["queue_s"] for r in rows)
    first = [r["start_time_s"] - (r["completion_time_s"] - r["jct_s"]) for r in rows]
    resume = [r["queue_s"] - start for r, start in zip(rows, first)]
    if min(first) < 0 or min(resume) < 0:
        raise ValueError("Start time outside the measured waiting period")
    queued = [s for s in wait if s > 0]
    return dict(queued=len(queued), p95_queue_s=wait[ceil(.95 * len(wait)) - 1], max_queue_s=wait[-1],
                mean_queued_only_s=fmean(queued) if queued else None,
                p95_queued_only_s=queued[ceil(.95 * len(queued)) - 1] if queued else None,
                mean_initial_wait_s=fmean(first), mean_resume_wait_s=fmean(resume),
                initial_wait_jobs=sum(s > 0 for s in first), resume_wait_jobs=sum(s > 0 for s in resume))


def paired(a, b, ids):
    stats = compare(a, b, ids)
    x, y = ([run.jobs[j] for j in ids] for run in (a, b))
    wx, wy = waiting(x), waiting(y)
    stats.update(wx)
    stats.update({"control_" + k: v for k, v in wy.items()})
    for k in ("p95_queue", "max_queue", "mean_initial_wait", "mean_resume_wait"):
        stats[k + "_reduction_s"] = wy[k + "_s"] - wx[k + "_s"]
    delta = [i["queue_s"] - j["queue_s"] for i, j in zip(x, y)]
    # A policy can reduce the number of queued jobs while increasing their conditional mean.
    # Measure the same set of previously queued jobs as a separate, fixed-cohort comparison.
    previous = [i["queue_s"] for i, j in zip(x, y) if j["queue_s"] > 0]
    stats.update(queue_worse=sum(d > 0 for d in delta), queue_better=sum(d < 0 for d in delta),
                 queue_worse_pct=100 * sum(d > 0 for d in delta) / len(ids),
                 mean_wait_on_control_queued_s=fmean(previous) if previous else None,
                 control_queued_wait_reduction_s=wy["mean_queued_only_s"] - fmean(previous) if previous else None,
                 newly_queued=sum(i["queue_s"] > 0 == j["queue_s"] for i, j in zip(x, y)),
                 no_longer_queued=sum(j["queue_s"] > 0 == i["queue_s"] for i, j in zip(x, y)),
                 largest_queue_increase_s=max(0, max(delta)),
                 largest_queue_increase_job=ids[delta.index(max(delta))] if max(delta) > 0 else None,
                 share_slower_over_10pct=100 * stats["slower_over_10pct"] / len(ids),
                 jct_and_queue_better=stats["mean_jct_reduction_s"] > 0 and stats["mean_queue_reduction_s"] > 0,
                 jct_better_queue_no_worse=stats["mean_jct_reduction_s"] > 0 and stats["mean_queue_reduction_s"] >= 0)
    return stats


def summarize(pairs):
    groups = defaultdict(list)
    index = SCENARIO + ("policy", "control", "scope")
    for pair in pairs:
        groups[signature(pair, index)].append(pair)
    for key, group in sorted(groups.items()):
        joint = [x for x in group if x["beats_both"] is not None]
        row = dict(zip(index, key)) | dict(
            seeds="|".join(str(r["seed"]) for r in group), pairs=len(group),
            unguarded_pairs=sum(not x["guarded"] for x in group),
            improved_pairs=sum(x["mean_jct_reduction_s"] > 0 for x in group),
            queue_improved_pairs=sum(x["mean_queue_reduction_s"] > 0 for x in group),
            joint_improved_pairs=sum(x["jct_and_queue_better"] for x in group),
            both_available=len(joint), beats_both_pairs=sum(x["beats_both"] for x in joint),
            min_mean_jct_gain_pct=min(x["mean_jct_gain_pct"] for x in group),
            max_mean_jct_gain_pct=max(x["mean_jct_gain_pct"] for x in group))
        for field in ("mean_jct_gain_pct", "p95_jct_gain_pct", "makespan_gain_pct",
                      "mean_jct_reduction_s", "mean_queue_reduction_s", "mean_queue_gain_pct",
                      "mean_initial_wait_reduction_s", "mean_resume_wait_reduction_s",
                      "p95_queue_reduction_s", "max_queue_reduction_s", "queue_worse_pct",
                      "share_slower_over_10pct"):
            values = [x[field] for x in group]
            row[field] = None if None in values else fmean(values)
        yield row


def analyze(new, old=(), ablations=()):
    """Compare a new policy to each matched control. Require a valid pair for each scenario."""
    groups = defaultdict(dict)
    sources = None
    versions = {name: defaultdict(list) for name in VERSIONS}
    runs, pairs, coverage, joint, splits = [], [], [], [], []
    for origin, data in (("task3_2", new), ("task3_1", old)):
        for run in data:
            m, metrics = run.manifest, run.metrics
            policy = m["policy"]
            key = signature(m, KEY)
            if policy in groups[key]:
                raise ValueError(f"{run.name}: duplicate policy within a scenario")
            actual_sources = {k: m[k] for k in SOURCES}
            if sources is not None and sources != actual_sources:
                raise ValueError("Inconsistent sources or executor versions")
            sources = actual_sources
            for k in VERSIONS:
                if k in m:
                    versions[k][str(m[k])].append(run.name)
            if m["execution_policy"] != ("prop" if policy == "prop" else "share"):
                raise ValueError(f"{run.name}: unexpected base execution policy")
            if groups[key]:
                check_pair(run, next(iter(groups[key].values())))
            groups[key][policy] = run
            values = list(run.jobs.values())
            lookups = metrics["gpu_rounds_by_lookup"]
            alloc = metrics.get("allocation", {})
            retry = metrics.get("retry", {})
            runs.append(dict(run=run.name, origin=origin, **dict(zip(KEY, key)), policy=policy,
                             swap_exceptions=run.guards, total_rounds=metrics["rounds"],
                             wall_s=m["wall_seconds"], schedule_total_wall_s=metrics["schedule_total_wall_s"],
                             protected_trials=metrics.get("protection", {}).get("protected_trials", 0),
                             retry_attempts=retry.get("attempts", 0),
                             accepted_arrivals=retry.get("accepted_arrivals", 0),
                             accepted_restarts=retry.get("accepted_restarts", 0),
                             changed_contracts=alloc.get("changed_contracts", 0),
                             allocation_wall_s=alloc.get("allocation_wall_s", 0),
                             fallback_gpu_rounds_pct=100 * lookups.get("native_fallback", 0) / sum(lookups.values()),
                             **(measure(values) | waiting(values))))
    for key, group in sorted(groups.items()):
        scenario = dict(zip(KEY, key))
        missing = sorted(set(CONTROLS) - group.keys())
        coverage.append(dict(**scenario, present=sorted(group), missing_controls=missing))
        candidates = sorted(group.keys() - set(CONTROLS))
        wanted = {(p, q) for p in candidates for q in CONTROLS if q in group}
        wanted.update((p, q) for p, q in (*ABLATIONS, *ablations) if p != q and p in group and q in group)
        if not wanted or any(not any(p == c or q == c for p, q in wanted) for c in candidates):
            raise ValueError(f"{scenario}: missing same-budget control, supply one or use --ablate")
        for p in sorted({item[0] for item in wanted}):
            a = group[p]
            controls = sorted(q for policy, q in wanted if policy == p)
            for scope, ids in scopes(a):
                if not ids:
                    continue
                selected = sorted(ids)
                metrics = {q: paired(a, group[q], selected) for q in controls}
                both = None
                if all(q in metrics for q in PRIMARY):
                    both = all(metrics[q]["jct_and_queue_better"] for q in PRIMARY)
                    if scope == "all":
                        joint.append(dict(**scenario, policy=p, beats_both=both,
                                          guarded=any(group[x].guards for x in (p,) + PRIMARY)))
                for q in controls:
                    if scope == "all":
                        b = group[q]
                        times = decompose(a, b)
                        base_wait = [j for j in selected if b.jobs[j]["queue_s"] > 0]
                        times["nonqueue_reduction_s"] = (
                            times["mean_jct_reduction_s"] - metrics[q]["mean_queue_reduction_s"])
                        times["control_queued"] = len(base_wait)
                        times["mean_jct_reduction_control_queued_s"] = (
                            fmean(b.jobs[j]["jct_s"] - a.jobs[j]["jct_s"] for j in base_wait)
                            if base_wait else None)
                        splits.append(dict(**scenario, policy=p, control=q, **times))
                    pairs.append(dict(**scenario, policy=p, control=q, scope=scope,
                                      guarded=bool(a.guards or group[q].guards), beats_both=both, **metrics[q]))
    if not pairs:
        raise ValueError("No paired runs")
    audit = dict(runs=len(runs), archive_runs=sum(r["origin"] == "task3_1" for r in runs),
                 groups=coverage, sources=sources, joint=joint,
                 versions=versions, mixed_versions=[k for k, v in versions.items() if len(v) > 1],
                 checks="Drained, identical sources, submitted jobs, clocks, work, templates and budgets per pair.",
                 aggregation="Equal seed weights. Labels change on the same trace. Scope cohorts can overlap.",
                 gains="Positive reductions and gains favor the candidate. Blank relative gain for zero controls.",
                 waiting="Initial delay = start minus submission. Resume wait = total wait minus initial delay. "
                         "Queued-only metrics exclude zero waits separately for each policy and are blank if empty. "
                         "Control-queued metrics follow only the jobs with positive control wait on both policies.",
                 beat_rule="Strictly smaller mean JCT and mean wait vs both host_rank and share on the same seed. "
                           "Blank if either comparison is missing. Guarded marks a swap exception in the pair.",
                 slowdown="Count and percentage of jobs whose JCT increased by more than 10 percent.")
    return {"runs": runs, "pairs": pairs, "summary": list(summarize(pairs)), "decomposition": splits}, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=DEFAULT / "runs")
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--ablate", nargs=2, action="append", metavar=("POLICY", "CONTROL"), default=[])
    args = p.parse_args()
    new, old = load_experiment(args.runs, args.archive)
    tables, audit = analyze(new, old, args.ablate)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    write_json(args.out / "analysis.json", audit)
    print(f"Validated {len(new)} new runs and {len(old)} archived controls across {len(audit['groups'])} scenarios")
    if audit["mixed_versions"]:
        print("Review mixed versions in analysis.json", audit["mixed_versions"])


if __name__ == "__main__":
    main()
