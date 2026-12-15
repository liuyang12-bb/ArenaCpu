"""Validate one or more completed cells, optionally merging already verified reports."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_analysis import load_run
from task3_1_audit import check_sources, require
from task3_2_audit import ARENA, ORACLE, audit
from task3_2_matrix import BASE, dirname, matrix


FILES = ("run.json", "policy.json", "metrics.json", "jobs.json", "rounds.jsonl.gz",
         "decisions.jsonl.gz", "swap_events.json", "stderr.log")


def hashes(path, retry):
    return {k: digest(path / k) for k in FILES + (("admissions.jsonl",) if retry else ())}


@lru_cache(maxsize=32)
def code(name):
    return digest(ROOT / "tools" / f"{name}.py")


def check_config(path, arena):
    run = load_run(path)
    check_sources(path, run, arena)
    m = run.manifest
    retry = "retry" in m["policy"]
    require(m["execution_policy"] == "share" and m["min_rate_ratio"] == .80, "Changed floor or control")
    require(m["diagnostic_sha256"] == code("task3_1_rank") and m["allocator_sha256"] == code("task3_2_allocate")
            and m["task32_sha256"] == code("task3_2_run"), "Changed allocator, control or launcher")
    if retry:
        require(m["retry_sha256"] == code("task3_2_retry"), "Changed retry handler")
    if m["policy"] == "reserve_retry":
        require(m["reserve_sha256"] == code("task3_2_reserve"), "Changed headroom logic")
        reserve = read_json(path / "policy.json")["reserve"]
        require(reserve["cards"] == 16 and reserve["protected_searches"] > 0, "Missing headroom control")
    require((path / "admissions.jsonl").exists() == retry, "Unexpected retry configuration")
    return run


def check_actions(path, run):
    data = read_json(path / "policy.json")
    stats = Counter()
    if "retry" in run.manifest["policy"]:
        retry = data["retry"]
        with (path / "admissions.jsonl").open(encoding="utf8") as f:
            for event in map(json.loads, f):
                job = run.jobs[event["job"]]
                require(event["current"] // 2 == event["tried"] and
                        event["requested"] == job["requested_gpus"] and
                        event["requested"] <= event["allocated"] * 4 <= event["tried"] * 4 and
                        event["allocated"] == sum(event["layout"]), "Invalid retry size")
                require(job["arrive_round"] <= event["round"] < run.metrics["rounds"], "Invalid retry round")
                require(0 <= event["budget_out"] <= event["budget_in"], "Invalid migration allowance")
                stats["accepted_restarts" if event["restart"] else "accepted_arrivals"] += 1
        for k in ("accepted_restarts", "accepted_arrivals"):
            require(stats[k] == retry.get(k, 0), "Retry count mismatch")
        require(sum(stats.values()) + retry.get("failed", 0) + retry.get("rejected", 0)
                == retry.get("attempts", 0), "Missing retry outcomes")
    with gzip.open(path / "decisions.jsonl.gz", "rb") as stream:
        for d in map(json.loads, stream):
            if d["kind"] == "arrival":
                stats["arrival_multiple"] += 1
                stats["arrival_changed"] += d["selected"] != d["arena"]
                continue
            require(d["kind"] == "upgrade", "Unknown decision")
            options = d["candidates"]
            eligible = (i for i, item in enumerate(options) if item[2] is not None)
            pick = max(eligible, key=lambda i: (options[i][2], options[i][1]), default=None)
            require(d["selected"] == pick, "Unexpected score veto or winner")
            stats["upgrade_with_options"] += 1
            stats["upgrade_candidates"] += len(options)
    for k in ("arrival_multiple", "arrival_changed", "upgrade_with_options", "upgrade_candidates"):
        require(stats[k] == data.get(k, 0), "Policy counters differ")
    return dict(stats)


def validate(path, out=BASE, arena=ARENA):
    run = check_config(path, arena)
    actions = check_actions(path, run)
    row = audit(path, arena)
    row.update(actions=actions, artifact_sha256=hashes(path, "retry" in run.manifest["policy"]),
               auditor_sha256=code("task3_2_audit"))
    write_json(out / "audit" / (path.name + ".json"), row)
    print(path.name, row["rounds"], "rounds verified", flush=True)
    return row


def merge(runs=BASE / "runs", out=BASE, arena=ARENA):
    files = {p.name for p in runs.iterdir() if p.is_dir()}
    require(files == {dirname(c) for c in matrix()}, "Incomplete or unexpected matrix")
    rows = []
    oracle = digest(ORACLE / "gpu_rates.json")
    for cell in matrix():
        name = dirname(cell)
        path = runs / name
        run = check_config(path, arena)
        m = run.manifest
        require((m["cpu"], m["seed"], m["policy"], m["ram"]) == cell and m["rounds"] == 1440,
                "Cell and manifest differ")
        a = read_json(out / "audit" / (name + ".json"))
        require(a["actions"] == check_actions(path, run), "Decision ledger changed")
        require(a["run"] == name and a["auditor_sha256"] == code("task3_2_audit")
                and a["gpu_rates_sha256"] == oracle
                and a["artifact_sha256"] == hashes(path, "retry" in m["policy"]), "Stale audit")
        rows.append(a)
    result = {k: sum(r[k] for r in rows) for k in
              ("jobs", "rounds", "active_job_rounds", "queued_job_rounds", "swap_exceptions",
               "stderr_bytes", "budget_violations", "rate_mismatches")}
    result.update(cells=len(rows), runs=rows)
    write_json(out / "audit.json", result)
    print("Verified matrix", result["cells"], "runs", result["jobs"], "jobs", result["rounds"], "rounds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--runs", type=Path, default=BASE / "runs")
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--cells", nargs="+")
    p.add_argument("--merge", action="store_true", help="Only combine per-run audits after checking hashes")
    args = p.parse_args()
    if not args.merge:
        for name in args.cells or [dirname(c) for c in matrix()]:
            validate(args.runs / name, args.out, args.arena)
    if not args.cells:
        merge(args.runs, args.out, args.arena)
