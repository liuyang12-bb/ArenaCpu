"""Analyze the audited small-job replays. Do not pool repeated Helios workloads."""
import argparse
from pathlib import Path
from statistics import fmean

from task2_8_prepare import digest, read_json
from task3_1_analysis import INPUTS, check_pair, load_run, signature
from task3_1_audit import require
from task3_1_decompose import decompose
from task3_2_validate import hashes, code
from task3_3_analysis import analyze, load_experiment
from task3_3_load import sum_submission, write_csv
from task3_3_scenarios import breakdown
from task3_3_small import CELLS, FACTORS, SEEDS, OUT
from task3_3_small_checked import DEFAULT


def check_stream(original, compressed, factor):
    fields = tuple(k for k in INPUTS if k != "arrive_round")
    require(original.origin == compressed.origin and original.jobs.keys() == compressed.jobs.keys(),
            "Different arrival origin or jobs across arrival factors")
    for j, r in compressed.jobs.items():
        base = original.jobs[j]
        require(signature(base, fields) == signature(r, fields) and
                r["arrive_round"] == base["arrive_round"] // factor, f"Changed job {j} across factors")


def compare_previous(checked, original):
    """Report every interrupted run, never substitute partial job or timeline metrics."""
    rows = []
    for factor in FACTORS:
        for name, cell in CELLS.items():
            rel = Path(f"x{factor}/runs") / name
            current, previous = checked / rel, original / rel
            new = load_run(current)
            old_config = read_json(previous / "run.json")
            for key in ("policy", "seed", "topology_sha256", "trace_sha256", "small_sha256", "arrival_factor"):
                require(old_config[key] == new.manifest[key], "Changed conditions in previous replay")
            require("final_state_sha256" not in old_config and (previous / "swap_events.json").is_file(),
                    "Original replay was guarded or still running")
            status, changed = "incomplete", None
            if (previous / "policy.json").exists():
                old = load_run(previous)
                check_pair(new, old)
                changed = sum(new.jobs[j] != old.jobs[j] for j in new.jobs)
                status = "drained"
            rows.append(dict(factor=factor, seed=cell.seed, policy=cell.policy, original_status=status,
                             changed_job_records=changed, invalid_candidates=new.manifest["invalid_candidates"],
                             original_console_sha256=digest(previous / "stdout.log.gz")))
    write_csv(checked / "original_status.csv", rows)


def summarize(out):
    pairs, summary, activity, originals = [], [], [], {}
    for factor in FACTORS:
        root = out / f"x{factor}"
        audit = read_json(root / "audit.json")
        ledger = {r["run"]: r for r in audit["runs"]}
        require(ledger.keys() == CELLS.keys() and audit["cells"] == len(CELLS) == len(audit["runs"])
                and audit["cluster_gpus"] == 320 and audit["arrival_factor"] == factor, "Incomplete audit")
        runs, _ = load_experiment(root / "runs", archive=None)
        by_name = {run.name: run for run in runs}
        require(by_name.keys() == CELLS.keys(), "Missing or unexpected run")
        for name, cell in CELLS.items():
            run, record = by_name[name], ledger[name]
            path = root / "runs" / name
            require(record["artifact_sha256"] == hashes(path, "retry" in cell.policy)
                    and record["auditor_sha256"] == code("task3_3_small_audit")
                    and record["small_sha256"] == code("task3_3_small")
                    and record["final_state_sha256"] == code("task3_3_small_checked")
                    and record["rejection_log_sha256"] == digest(path / "rejections.json")
                    and not record["budget_violations"] and not record["rate_mismatches"], "Invalid audit")
            if factor == 1:
                originals[name] = run
            check_stream(originals[name], run, factor)
            n = run.manifest["rounds"]
            phases = [v for k, v in record["scopes"].items() if k not in ("all", "drain")]
            require(sum(v["rounds"] for v in phases) == n, "Bad submission window")
            shared = sum(x["multi_job_node_rounds"] for x in phases)
            used = sum(x["node_rounds"] for x in phases)
            base = record["scopes"]["all"]
            retry = run.metrics.get("retry", {})
            activity.append(dict(factor=factor, seed=cell.seed, policy=cell.policy, submission_rounds=n,
                                 assigned_gpu_pct=100 * sum_submission(record["gpu_rounds"]) / (320 * n),
                                 shared_node_pct=100 * shared / used,
                                 full_rounds=sum_submission(record["full_rounds"]),
                                 cpu_changed_job_rounds=base["cpu_changed_job_rounds"],
                                 ram_gain_job_rounds=base["ram_gain_job_rounds"],
                                 retries=retry.get("attempts", 0), swap_guarded=bool(run.guards),
                                 invalid_candidates=record["invalid_candidates"]))
        tables, meta = analyze(runs)
        require(not meta["mixed_versions"], "Inconsistent policy versions")
        for row in tables["pairs"]:
            if row["scope"] != "all":
                continue
            get = lambda p: by_name[f"helios_c6_s{row['seed']}_{p}"]
            info = decompose(get(row["policy"]), get(row["control"]))
            pairs.append(dict(factor=factor, **row, trimmed_mean_jct_gain_pct=info["trimmed_mean_jct_gain_pct"]))
        for row in tables["window_summary"]:
            if row["scope"] != "all":
                continue
            group = [v for v in pairs if v["factor"] == factor and v["policy"] == row["policy"]
                     and v["control"] == row["control"]]
            require(sorted(v["seed"] for v in group) == list(SEEDS), "Incomplete seed comparison")
            gains = [v["mean_jct_gain_pct"] for v in group]
            summary.append(dict(factor=factor, jobs_per_seed=group[0]["jobs"],
                                min_mean_jct_gain_pct=min(gains), max_mean_jct_gain_pct=max(gains),
                                trimmed_mean_jct_gain_pct=fmean(v["trimmed_mean_jct_gain_pct"] for v in group),
                                meets_target=row["mean_jct_gain_pct"] >= 10 and row["p95_jct_gain_pct"] >= 0
                                and row["mean_queue_reduction_s"] >= 0, **row))
    for label, rows in (("summary", summary), ("by_seed", pairs), ("activity", activity)):
        write_csv(out / f"{label}.csv", rows)
    steps = list(breakdown([r for r in pairs if r["policy"] == "joint_retry"], ("factor",)))
    write_csv(out / "steps.csv", steps)
    print(len(activity), "replays,", len(pairs), "paired comparisons,", len(summary), "summary rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--compare-original", nargs="?", type=Path, const=OUT)
    args = parser.parse_args()
    summarize(args.out)
    if args.compare_original:
        compare_previous(args.out, args.compare_original)
