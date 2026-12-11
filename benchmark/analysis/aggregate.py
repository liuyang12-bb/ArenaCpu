"""Validate formal raw results and compute an auditable five-replicate summary."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics as stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "cpu_benchmark"
PROCESSED = ROOT / "data" / "cpu_benchmark" / "processed"
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
       2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
ID_FIELDS = ("config_id", "workload", "scenario", "affinity_kind", "cpu_cores", "cpu_affinity", "num_workers",
             "batch_size", "sequence_length", "prefetch_factor", "cohort")
METRICS = ("processed_samples", "processed_tokens", "samples_per_second", "tokens_per_second", "sequences_per_second",
           "cpu_seconds", "cpu_seconds_per_sample", "cpu_seconds_per_token", "cpu_utilization_pct",
           "parent_rss_mb", "worker_rss_mb", "process_tree_rss_mb", "peak_memory_mb", "peak_private_commit_mb",
           "end_tree_uss_mb", "prefetch_shared_buffer_mb", "wall_time_seconds", "warmup_actual_seconds", "startup_seconds",
           "host_other_cpu_cores_avg", "min_host_available_mb", "total_trial_seconds")


def mean_ci(values):
    xs = [x for x in values if x is not None]
    n = len(xs)
    if not n:
        return None
    mean = stats.fmean(xs)
    sd = stats.stdev(xs) if n > 1 else None
    t = T95[n - 2] if 1 < n <= 31 else 1.96
    half = t * sd / math.sqrt(n) if sd is not None else None
    return {"mean": mean, "sd": sd, "ci95_low": mean - half if half is not None else None,
            "ci95_high": mean + half if half is not None else None, "n": n, "min": min(xs), "max": max(xs)}


def jsonl(path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.endswith("\n"):
                    raise ValueError(f"Incomplete JSONL row at {path}:{lineno}")
                yield json.loads(line)


def check_record(record, entry, plan):
    for k, v in entry.items():
        if record.get(k) != v:
            raise ValueError(f"Result does not match planned {k}: {entry['run_id']}")
    bs, seq, batches = record["batch_size"], record["sequence_length"], record["batches"]
    samples, tokens = bs * batches, bs * (seq or 0) * batches
    cpus = record["cpu_affinity"]
    env = plan["host"]
    ds = plan["datasets"][record["workload"]]
    errors = [
        (record["profile"] != "formal", "not a formal trial"),
        (record["implementation_commit"] != plan["implementation_commit"], "implementation provenance differs"),
        (record["dataset_sha256"] != ds["source_sha256"], "dataset hash differs"),
        (record["software_versions"] != env["software_versions"], "software versions differ"),
        (record["actual_cpu_affinity"] != cpus or len(cpus) != record["cpu_cores"], "parent affinity differs"),
        (record["worker_cpu_affinities"] != [cpus] * record["num_workers"], "worker affinity differs"),
        (len(record["worker_cpu_seconds"]) != record["num_workers"], "worker CPU counters missing"),
        (samples != record["processed_samples"] or tokens != record["processed_tokens"], "bad sample/token counts"),
        (samples < record["min_wrn_images"] if seq is None else tokens < record["min_gpt_tokens"], "sample floor not met"),
        (record["wall_time_seconds"] + .005 < record["measurement_seconds"], "measurement window too short"),
        (record["warmup_actual_seconds"] + .005 < record["warmup_seconds"], "warm-up window too short"),
        (record["cpu_seconds"] <= 0 or not math.isclose(record["cpu_seconds"], record["parent_cpu_seconds"] +
                                                       sum(record["worker_cpu_seconds"])), "invalid CPU total"),
        (record["memory_sample_count"] < 2, "memory start/end sample missing"),
    ]
    if bad := [message for failed, message in errors if failed]:
        raise ValueError(f"Invalid trial {entry['run_id']}: {bad}")


def summarize(results):
    plan = json.loads((results / "plan.json").read_text(encoding="utf-8"))
    entries = {entry["run_id"]: entry for entry in plan["runs"]}
    if len(entries) != plan["planned_runs"]:
        raise ValueError("Plan run IDs are not unique")
    by_config, collected = defaultdict(list), {}
    for workload in ("wide_resnet", "gpt"):
        for row in jsonl(results / workload / "trials.jsonl"):
            run_id = row["run_id"]
            if run_id not in entries or run_id in collected:
                raise ValueError(f"Unexpected or duplicate run ID: {run_id}")
            check_record(row, entries[run_id], plan)
            by_config[row["config_id"]].append(row)
            collected[run_id] = row
    configs = []
    representatives = {row["config_id"]: row for row in plan["runs"]}
    for cid, fields in sorted(representatives.items()):
        trials = by_config[cid]
        duration = [r["wall_time_seconds"] for r in trials]
        stage_names = sorted({k for r in trials for k in r["stage_wall_seconds"]})
        rows = {k: mean_ci([r.get(k) for r in trials]) for k in METRICS}
        stage = {k: mean_ci([r["stage_wall_seconds"][k] / r["processed_samples"] for r in trials]) for k in stage_names}
        configs.append({**{k: fields[k] for k in ID_FIELDS}, "n": len(trials), "eligible": len(trials) >= plan["replicates"],
                        "run_ids": [r["run_id"] for r in trials], "stats": rows, "stage_wall_s_per_sample": stage,
                        "formal_window_s": {"min": min(duration), "max": max(duration)} if duration else None})
    success = Counter(r["scenario"] for r in collected.values())
    plan_counts = Counter(r["scenario"] for r in entries.values())
    eligible = Counter(r["scenario"] for r in configs if r["eligible"])
    errors = [r for r in jsonl(results / "events.jsonl") if r["exit_code"]]
    statuses = {"planned_runs": len(entries), "successful_runs": len(collected), "failed_attempts": len(errors),
                "planned_configs": plan["planned_configs"], "eligible_configs": sum(eligible.values()),
                "repeats_per_config": plan["replicates"], "planned_runs_by_scenario": plan_counts,
                "successful_runs_by_scenario": success, "eligible_configs_by_scenario": eligible,
                "missing_run_ids": sorted(entries.keys() - collected.keys()),
                "first_trial_utc": min((r["timestamp"] for r in collected.values()), default=None),
                "last_trial_utc": max((r["timestamp"] for r in collected.values()), default=None)}
    output = {"schema_version": 1, "coverage": statuses, "machine": plan["host"], "datasets": plan["datasets"],
              "implementation_commit": plan["implementation_commit"], "random_order_seed": plan["random_order_seed"],
              "cache_mode": plan["cache_mode"], "estimator": "mean and two-sided 95% t interval for repeated runs",
              "configs": configs}
    return output, sorted(collected.values(), key=lambda r: r["order_index"])


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def save_aggregates(results=RESULTS, processed=PROCESSED):
    output, raw = summarize(results)
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "summary.json").write_text(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    group_rows = []
    for cfg in output["configs"]:
        row = {k: cfg[k] for k in (*ID_FIELDS, "n", "eligible")}
        for metric in METRICS:
            values = cfg["stats"][metric] or {}
            row.update({metric + "_" + k: values.get(k) for k in ("mean", "sd", "ci95_low", "ci95_high")})
        group_rows.append(row)
    if group_rows:
        write_csv(processed / "configuration_summary.csv", group_rows, list(group_rows[0]))
    write_csv(processed / "trial_metrics.csv", raw, [*ID_FIELDS, "replicate", "run_id", "order_index", "timestamp",
                                                    *METRICS, "stage_wall_seconds", "worker_cpu_seconds"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    args = parser.parse_args()
    coverage = save_aggregates(args.results, args.processed)["coverage"]
    print(json.dumps({k: v for k, v in coverage.items() if k != "missing_run_ids"}, indent=2))


if __name__ == "__main__":
    main()
