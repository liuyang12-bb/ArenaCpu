"""Compare fully drained Task 3.1 runs with the same arrivals, work and templates."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import fmean

from task2_8_prepare import ROOT, read_json, write_json


DEFAULT = ROOT / "results/task3_1"
SCENARIO = ("rounds", "cpu", "ram", "percent", "supply", "skip_rounds", "input_map", "overhead")
SOURCES = ("arena_commit", "arena_db_sha256", "catalog_sha256", "executor_sha256",
           "topology_sha256", "trace_sha256", "fast_sha256", "fast_extra_sha256", "guard_sha256")
INPUTS = ("arrive_round", "batch", "model_key", "input_iter", "family", "requested_gpus",
          "k_samples_per_s", "reference_seconds", "reference_device_key", "reference_source", "template")
MAIN = ("share", "prop", "idle", "gpu_norm", "host_aware")
ABLATIONS = ("host_upgrade", "host_arrival", "host_rank", "gpu_rank")
COMPARISONS = ([(p, "share") for p in MAIN[1:] + ABLATIONS]
               + [("share", "prop"), ("host_rank", "prop"), ("host_rank", "idle"),
                  ("host_rank", "gpu_rank"), ("gpu_rank", "gpu_norm")]
               + [("host_aware", p) for p in MAIN[1:4] + ABLATIONS])
METRICS = ("mean_jct_s", "p95_jct_s", "mean_queue_s", "makespan_s")


@dataclass
class Run:
    name: str
    manifest: dict
    metrics: dict
    jobs: dict
    origin: float

    @property
    def guards(self):
        events = self.manifest["swap_exceptions"]
        return len(events) if isinstance(events, list) else int(events)


def load_run(path):
    info = read_json(path / "run.json")
    stats = read_json(path / "metrics.json")
    rows = read_json(path / "jobs.json")
    jobs = {r["job"]: r for r in rows}
    if (stats["stop_reason"] != "drained" or not jobs or len(jobs) != len(rows)
            or len(jobs) != stats["submitted"] or len(jobs) != stats["completed"]):
        raise ValueError(f"{path}: incomplete drain, duplicate jobs or inconsistent counts")
    origins = set()
    for key, r in jobs.items():
        if (r["remaining_iterations"] != 0 or not all(isfinite(r[k]) for k in (
                "jct_s", "queue_s", "completion_time_s", "start_time_s", "k_samples_per_s", "reference_seconds"))
                or not 0 <= r["queue_s"] < r["jct_s"] or not 0 <= r["arrive_round"] < info["rounds"]):
            raise ValueError(f"{path}: unfinished job or invalid measurements for {key}")
        submitted = r["completion_time_s"] - r["jct_s"]
        origins.add(submitted - r["arrive_round"] * 300)
        if not submitted <= r["start_time_s"] <= submitted + r["queue_s"]:
            raise ValueError(f"{path}: inconsistent start and queue times for {key}")
    if len(origins) != 1:
        raise ValueError(f"{path}: inconsistent submission clock")
    for field, value in measure(rows).items():
        if field in stats and not isclose(value, stats[field], rel_tol=1e-12):
            raise ValueError(f"{path}: recomputed {field} differs from metrics")
    return Run(path.name, info, stats, jobs, origins.pop())


def signature(mapping, fields):
    return tuple(mapping[k] for k in fields)


def check_pair(a, b):
    fields = SCENARIO + ("seed",) + SOURCES
    if (signature(a.manifest, fields) != signature(b.manifest, fields)
            or a.origin != b.origin or a.jobs.keys() != b.jobs.keys()):
        raise ValueError(f"{a.name} vs {b.name}: different conditions, clock or job set")
    for job, row in a.jobs.items():
        if signature(row, INPUTS) != signature(b.jobs[job], INPUTS):
            raise ValueError(f"{a.name} vs {b.name}: different inputs for {job}")


def scopes(run):
    yield "all", list(run.jobs)
    if run.manifest["rounds"] >= 1440:
        for name, lo, hi in (("early_arrivals", 0, 240), ("busy_arrivals", 960, 1440)):
            yield name, [key for key, r in run.jobs.items() if lo <= r["arrive_round"] < hi]
    sensitive = ("cpu_sensitive", "cpu_cache_sensitive")
    yield "sensitive", [key for key, r in run.jobs.items() if r["template"] in sensitive]
    for name in sensitive + ("low_sensitivity",):
        yield name, [key for key, r in run.jobs.items() if r["template"] == name]


def measure(rows):
    jct = sorted(r["jct_s"] for r in rows)
    return dict(jobs=len(rows), mean_jct_s=fmean(jct), p95_jct_s=jct[ceil(.95 * len(jct)) - 1],
                mean_queue_s=fmean(r["queue_s"] for r in rows),
                makespan_s=max(r["completion_time_s"] for r in rows)
                - min(r["completion_time_s"] - r["jct_s"] for r in rows),
                queued=sum(r["queue_s"] > 0 for r in rows), changes=sum(r["changes"] for r in rows))


def compare(a, b, ids):
    new, old = ([run.jobs[j] for j in ids] for run in (a, b))
    delta = [x["jct_s"] - y["jct_s"] for x, y in zip(new, old)]
    ratios = [d / r["jct_s"] for d, r in zip(delta, old)]
    result = dict(jobs=len(ids), faster=sum(d < 0 for d in delta), equal=delta.count(0),
                  slower=sum(d > 0 for d in delta), slower_over_10pct=sum(x > .1 for x in ratios),
                  largest_slowdown_pct=100 * max(0, max(ratios)),
                  largest_slowdown_job=ids[ratios.index(max(ratios))] if max(ratios) > 0 else None)
    x, y = measure(new), measure(old)
    for field in METRICS:
        # Relative change is undefined for controls with zero queue time.
        reduction = y[field] - x[field]
        result[field] = x[field]
        result["control_" + field] = y[field]
        result[field[:-2] + "_reduction_s"] = reduction
        result[field[:-2] + "_gain_pct"] = 100 * reduction / y[field] if y[field] else None
    result["changes_delta"] = x["changes"] - y["changes"]
    return result


def summarize(pairs):
    """Each paired seed carries equal weight. Do not pool jobs across overlapping trials."""
    grouped = defaultdict(list)
    index = SCENARIO + ("policy", "control", "scope")
    for row in pairs:
        grouped[signature(row, index)].append(row)
    for key, group in sorted(grouped.items()):
        gains = [r["mean_jct_gain_pct"] for r in group]
        yield dict(zip(index, key)) | dict(
            seeds="|".join(str(r["seed"]) for r in group),
            pairs=len(group), unguarded_pairs=sum(not r["guarded"] for r in group),
            improved_pairs=sum(v > 0 for v in gains), mean_jct_gain_pct=fmean(gains),
            min_mean_jct_gain_pct=min(gains), max_mean_jct_gain_pct=max(gains),
            p95_jct_gain_pct=fmean(r["p95_jct_gain_pct"] for r in group),
            mean_queue_reduction_s=fmean(r["mean_queue_reduction_s"] for r in group),
            makespan_gain_pct=fmean(r["makespan_gain_pct"] for r in group),
            slower_pct=fmean(100 * r["slower"] / r["jobs"] for r in group),
            share_slower_over_10pct=fmean(100 * r["slower_over_10pct"] / r["jobs"] for r in group))


def analyze(runs):
    groups = defaultdict(dict)
    run_rows, pairs, coverage = [], [], []
    versions = {k: defaultdict(list) for k in ("launcher_sha256", "policy_sha256")}
    sources = None
    for r in runs:
        m, s = r.manifest, r.metrics
        key, policy = signature(m, SCENARIO + ("seed",)), m["policy"]
        if policy not in MAIN + ABLATIONS or policy in groups[key]:
            raise ValueError(f"{r.name}: duplicate or unknown policy {policy}")
        if m["execution_policy"] != ("prop" if policy == "prop" else "share"):
            raise ValueError(f"{r.name}: unexpected resource sharing rule")
        if policy not in ("prop", "share"):
            versions["policy_sha256"][m["policy_sha256"]].append(r.name)
        versions["launcher_sha256"][m["launcher_sha256"]].append(r.name)
        current_sources = {k: m[k] for k in SOURCES}
        if sources is not None and current_sources != sources:
            raise ValueError("Cannot summarize across different sources or executors")
        sources = current_sources
        if groups[key]:
            check_pair(r, next(iter(groups[key].values())))
        groups[key][policy] = r
        counts = s["gpu_rounds_by_lookup"]
        run_rows.append(dict(run=r.name, **dict(zip(SCENARIO + ("seed",), key)), policy=policy,
                             swap_exceptions=r.guards, total_rounds=s["rounds"], wall_s=m["wall_seconds"],
                             schedule_total_wall_s=s["schedule_total_wall_s"],
                             fallback_gpu_rounds_pct=100 * counts.get("native_fallback", 0) / sum(counts.values()),
                             **measure(list(r.jobs.values()))))
    if not groups:
        raise ValueError("No completed runs found")
    for key, group in sorted(groups.items()):
        scenario = dict(zip(SCENARIO + ("seed",), key))
        coverage.append(dict(**scenario, present=sorted(group), missing_main=sorted(set(MAIN) - group.keys())))
        for policy, control in COMPARISONS:
            if policy not in group or control not in group:
                continue
            a, b = group[policy], group[control]
            for scope, ids in scopes(a):
                if ids:
                    pairs.append(dict(**scenario, policy=policy, control=control, scope=scope,
                                      guarded=bool(a.guards or b.guards), **compare(a, b, sorted(ids))))
    if not pairs:
        raise ValueError("No matched policy pair")
    audit = dict(runs=len(run_rows), groups=coverage, sources=sources, versions=versions,
                 mixed_versions=[k for k in versions if len(versions[k]) > 1],
                 checks="Drained, same job identities, reconstructed submission clock, inputs and sources.",
                 aggregation="Equal weight for each paired seed within a scenario. The trace is shared.",
                 scopes="Follow each cohort through completion. Early [0,240), busy [960,1440). "
                        "Sensitive combines cpu_sensitive and cpu_cache_sensitive. Cohorts overlap.",
                 slowdown="Pairs list counts. Summary gives the mean across seeds of affected job percentages.",
                 gain="100 * (control - policy) / control. Blank if control is zero. Positive favors policy.")
    return {"runs": run_rows, "pairs": pairs, "summary": list(summarize(pairs))}, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=DEFAULT / "runs")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    tables, audit = analyze(load_run(p) for p in sorted(args.runs.iterdir()) if p.is_dir())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    write_json(args.out / "analysis.json", audit)
    print(f"Validated {audit['runs']} runs in {len(audit['groups'])} scenarios")
    if audit["mixed_versions"]:
        print("Review mixed versions in analysis.json", audit["mixed_versions"])


if __name__ == "__main__":
    main()
