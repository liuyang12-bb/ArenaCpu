"""Validate time samples, score accuracy, and unchanged controls for Task 3.5."""
import argparse
from collections import defaultdict
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import fmean

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_parity import contents
from task3_5_policy import p95
from task3_5_run import BASE, POLICIES, baseline, versions

COUNTS = ("trials", "arrival", "upgrade", "preview_changes", "guard_changes", "cpu_changes",
          "expansions", "cpu_lift", "cpu_dominated", "filtered", "filtered_live",
          "filtered_contract_kept", "filtered_faster", "option", "protected_bonus", "selected_not_running")
MEASURES = ("committed", "selected", "stable_layout")
TOTALS = ("solve_requests", "solves", "solver_wall_s", "evaluation_wall_s", "candidates", "scoring_s",
          "shared_s", "preview_s")


def check_timing(samples, timing, duration):
    total, active = [], []
    keys = {k: [] for k in TOTALS}
    for j, sample in enumerate(samples):
        value = sample["schedule_s"]
        require(j == sample["round"] and value >= 0, "Invalid timing row")
        total.append(value)
        if sample["decision"]:
            active.append(value)
            for k in keys:
                keys[k].append(sample.get(k, 0))
    require(len(total) == timing["rounds"] and len(active) == timing["decisions"], "Inconsistent clocks")
    require(isclose(sum(total), duration, rel_tol=1e-10), "Schedule time sum differs")
    require(p95(total) == timing["p95_s"] and p95(active) == timing["decision_p95_s"], "Incorrect P95")
    for key, values in keys.items():
        require(isclose(sum(values), timing[key], rel_tol=1e-10) and p95(values) == timing[key+"_p95"],
                f"Inconsistent timing of {key}")
    require(timing["solves"] <= timing["solve_requests"], "Impossible solver hit count")


def single(path, ledger):
    data = read_json(path / "telemetry.json")
    name, t, a = data["policy"], data["timing"], data["accuracy"]
    manifest, metrics = (read_json(path / f) for f in ("run.json", "metrics.json"))
    require(manifest["policy"] == name and not manifest["shadow"] and metrics["rounds"] == t["rounds"]
            and all(manifest[k] == v for k, v in versions().items()), "Unfrozen source or ledger")
    require(a["committed"] > 0 and a["committed_dp_errors"] == 0 and
            a["stable_layout"] <= a["selected"] <= a["committed"], "Deployment error")
    with gzip.open(path / "timing.jsonl.gz", "rb") as f:
        check_timing(map(json.loads, f), t, metrics["schedule_total_wall_s"])
    row = dict(run=path.name, cpu=manifest["cpu"], seed=manifest["seed"], policy=name,
               **{k: data["counts"].get(k, 0) for k in COUNTS}, **t)
    row.update(p95_ms=t["p95_s"]*1000, decision_p95_ms=t["decision_p95_s"]*1000,
               solves_per_decision=t["solves"]/t["decisions"],
               requests_per_decision=t["solve_requests"]/t["decisions"],
               shared_us_per_candidate=t["shared_s"]*1e6/t["candidates"],
               preview_us_per_candidate=t["preview_s"]*1e6/t["candidates"])
    for group in MEASURES:
        n = row[group] = a[group]
        for key in ("dp", "shared"):
            field = group+"_"+key
            row[field+"_errors"] = a[field+"_errors"]
            row[field+"_mape_pct"] = a[field+"_ape"]*100/n
    if ledger is not None:
        scope = ledger["scopes"]["all"]
        for k in ("job_rounds", "cpu_changed_job_rounds", "ram_changed_job_rounds", "ram_gain_job_rounds",
                  "ram_loss_job_rounds", "normalized_ram_delta"):
            row[k] = scope[k]
    return row


def shadow(path, archive):
    a, b = load_run(path), load_run(archive)
    check_pair(a, b)
    require(a.jobs == b.jobs and a.manifest["policy"] == "reference" and b.manifest["policy"] == "recover",
            "Reference changes a job or is not paired with Recover")
    hashes = {}
    for name in ("rounds.jsonl.gz", "decisions.jsonl.gz", "admissions.jsonl", "rejections.json"):
        sha = contents if name.endswith(".gz") else digest
        hashes[name] = sha(path/name)
        require(hashes[name] == sha(archive/name), f"Changed control: {name}")
    return dict(jobs=len(a.jobs), rounds=a.metrics["rounds"], changed_jobs=0, uncompressed_sha256=hashes,
                telemetry=single(path, None))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cpu"], row["policy"]].append(row)
    for (cpu, policy), batch in sorted(groups.items()):
        summary = dict(cpu=cpu, policy=policy, runs=len(batch))
        for field in ("p95_ms", "decision_p95_ms", "solves_per_decision", "requests_per_decision",
                      "shared_us_per_candidate", "preview_us_per_candidate", "solve_requests_p95",
                      "solves_p95", "scoring_s", "solver_wall_s", "shared_s", "preview_s"):
            summary[field] = fmean(r[field] for r in batch)
        for field in (*COUNTS, "candidates", "job_rounds", "cpu_changed_job_rounds", "ram_changed_job_rounds",
                      "ram_gain_job_rounds", "ram_loss_job_rounds", "normalized_ram_delta", "rounds", "decisions"):
            summary[field] = sum(r[field] for r in batch)
        for group in MEASURES:
            n = summary[group] = sum(r[group] for r in batch)
            for key in ("dp", "shared"):
                field = group+"_"+key
                summary[field+"_errors"] = sum(r[field+"_errors"] for r in batch)
                summary[field+"_mape_pct"] = sum(r[field+"_mape_pct"]*r[group] for r in batch)/n
        yield summary


def analyze(stage, out):
    report = read_json(out / "audit.json")
    require(report["complete_matrix"] and report["complete_groups"] and not report["budget_violations"]
            and not report["rate_mismatches"], "Final audit required")
    ledger = {r["run"]: r for r in report["runs"] if r["source"] == "task3_5"}
    require(len(ledger) == len(POLICIES)*(1 if stage == "dev" else 10), "Missing interventions")
    rows = [single(out/"runs"/k, r) for k, r in sorted(ledger.items())]
    write_csv(out/"telemetry.csv", rows)
    write_csv(out/"summary_telemetry.csv", list(summarize(rows)))
    result = dict(versions=versions(), timing_files={k: digest(out/"runs"/k/"timing.jsonl.gz") for k in ledger},
                  stage=stage, cells=len(rows), execution_audit_sha256=digest(out/"audit.json"),
                  trials_audit_sha256=digest(out/"trials_audit.json"),
                  clocks="Original scheduler calls including dual scoring, diagnostic logging and guard. "
                         "Post-commit forecast checks and allocation in snapshot excluded. P95 is nearest rank.",
                  analysis="Last scored selection per running job and decision round vs actual speed. "
                           "Stable layout holds the node identities, card counts and GPU model fixed. "
                           "Committed uses the final GPU table just before the executor assigns quotas. "
                           "Counts summed, MAPE weighted by observations, timings averaged across seeds.")
    if stage == "dev":
        result["parity"] = shadow(out/"reference/philly_c6_s2901_reference",
                                  baseline.BASE/"dev/runs/philly_c6_s2901_recover")
        result.update(main_seeds=list(range(3301,3306)), cpu=[6, 3], policies=list(POLICIES),
                      window=[2000,5716], controls=["recover", "joint_retry", "share"])
        write_json(out/"freeze.json", result)
    else:
        require(result["versions"] == read_json(out.parent/"dev/freeze.json")["versions"], "Versions changed")
        write_json(out/"timing_audit.json", result)
    print("Verified all timing samples and prediction statistics", len(rows), "cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("dev", "main"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    analyze(args.stage, args.out or BASE/args.stage)
