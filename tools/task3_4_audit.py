"""Verify the existing Arena, host and admission contracts for Task 3.4 Philly runs.

This audit checks final placements, work, action logs and the final-state guard.
New admission estimates and recovery scores are outside its scope.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import gzip
from pathlib import Path

try:
    from orjson import loads
except ImportError:
    from json import loads

from task2_8_prepare import read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import check_pair, load_run
from task3_1_audit import audit_rows, require
from task3_2_audit import ARENA, HostAudit, SPEC
from task3_2_validate import code, hashes
import task3_3_audit as primary
from task3_3_load import write_csv
from task3_3_small_audit import audit_rejections


NEW = ("admit", "recover", "combined")
POLICIES = ("share", "host_rank", "retry_only", "joint_retry", *NEW)
WINDOWS = {(0, 1440): 794, (2000, 3716): 952}
TOTALS = primary.TOTALS + ("invalid_candidates",)
ACTIONS = ("arrival_multiple", "arrival_changed", "upgrade_with_options", "upgrade_candidates",
           "accepted_arrivals", "accepted_restarts")


def execution_view(run):
    """The new policies use joint host contracts and the original retry accounting."""
    name = run.manifest["policy"]
    require(name in POLICIES, f"Unknown policy {name}")
    if name in NEW:
        return replace(run, manifest=dict(run.manifest, policy="joint_retry"))
    return run


def check_manifest(run, meta):
    m = run.manifest
    policy = m["policy"]
    require(policy in POLICIES and m["cpu"] in (3, 6) and
            run.name == f"philly_c{m['cpu']}_s{m['seed']}_{policy}", "Cell and manifest differ")
    window = m["skip_rounds"], m["rounds"]
    require(m["trace_type"] == "philly" and m["trace_filename"] == primary.TRACES["philly"]
            and m["trace_sha256"] == meta["trace_hashes"]["philly"] and window in WINDOWS
            and len(run.jobs) == WINDOWS[window], "Unexpected Philly input or job count")
    require(m["task33_sha256"] == code("task3_3_run"), "Changed Task 3.3 launcher")
    require(m.get("final_state_sha256") == code("task3_3_small_checked"),
            "Missing or changed final-state guard")
    frozen = read_json(primary.FROZEN)
    for field in primary.CONTROLS:
        require(m[field] == frozen[field], f"Changed frozen setting {field}")
    retry = policy not in ("share", "host_rank")
    for key, module in primary.CODES.items():
        field = key + "_sha256"
        applies = (key != "retry" or retry) and (key != "policy" or policy != "share")
        require(code(module) == frozen[field], f"Changed frozen component {module}")
        require((m.get(field) == frozen[field]) if applies else field not in m, f"Invalid {field}")
    require(not run.metrics["gpu_runtime_modules"] and m["wall_seconds"] > 0, "Unexpected runtime")
    return retry


def validate(path, arena=ARENA, oracle=primary.ORACLE):
    path = Path(path)
    meta, rates = primary.load_rates(arena, oracle)
    run = load_run(path)
    retry = check_manifest(run, meta)
    m = run.manifest
    require((path / "admissions.jsonl").is_file() == retry, "Wrong retry artifact set")
    swaps = read_json(path / "swap_events.json")
    require(len(swaps) == run.guards and all(e["unchanged"] and e["line"] == 835 for e in swaps),
            "Unverified swap exception")
    guard = audit_rejections(path, run, rates)
    nodes = topology(arena / SPEC)
    source = primary.source_rows(arena / "traces" / primary.TRACES["philly"])
    primary.check_inputs(run, source, nodes, rates)
    view = execution_view(run)
    actions = primary.actions(path, view)
    host = HostAudit(view, nodes, read_json(CATALOG), rates)
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        ledger = audit_rows(run, host.verify(map(loads, stream)))
    scopes = host.summary()
    require(scopes["all"]["job_rounds"] == ledger["active_job_rounds"] and
            scopes["all"]["gpu_rounds"] == sum(ledger["gpu_rounds"].values()), "Incomplete ledger")
    row = dict(run=run.name, **ledger, **guard, scopes=scopes, policy=m["policy"],
               cpu=m["cpu"], ram=m["ram"], seed=m["seed"], trace_type=m["trace_type"],
               skip_rounds=m["skip_rounds"], submission_rounds=m["rounds"], origin_s=run.origin,
               trace_sha256=m["trace_sha256"], topology_sha256=m["topology_sha256"],
               gpu_rates_sha256=meta["gpu_rates_sha256"], stderr_bytes=(path / "stderr.log").stat().st_size,
               swap_exceptions=run.guards, budget_violations=0, rate_mismatches=0, actions=actions,
               artifact_sha256=hashes(path, retry), auditor_sha256=code("task3_4_audit"),
               primary_auditor_sha256=code("task3_3_audit"), guard_auditor_sha256=code("task3_3_small_audit"))
    print(run.name, row["rounds"], "rounds verified", flush=True)
    return row


def check_groups(runs, require_complete=False):
    controls, groups = {}, {}
    for run in runs:
        m = run.manifest
        key = (m["skip_rounds"], m["rounds"], m["cpu"], m["seed"])
        policy = m["policy"]
        group = groups.setdefault(key, set())
        require(policy in POLICIES and policy not in group, f"Invalid or repeated policy {policy}")
        if group:
            check_pair(run, controls[key])
        else:
            controls[key] = run
        group.add(policy)
    require(groups, "No replays found")
    coverage = []
    for (start, length, cpu, seed), present in sorted(groups.items()):
        missing = sorted(set(POLICIES) - present)
        require(not require_complete or not missing, f"Incomplete policy group c{cpu} s{seed}: {missing}")
        coverage.append(dict(skip_rounds=start, submission_rounds=length, cpu=cpu, seed=seed,
                             present=sorted(present), missing=missing))
    return coverage


def flat(row):
    columns = ("run", "trace_type", "skip_rounds", "submission_rounds", "cpu", "ram", "seed",
               "policy", *TOTALS, "changes")
    summary = {k: row[k] for k in columns}
    summary.update({k: row["actions"].get(k, 0) for k in ACTIONS})
    summary.update(row["scopes"]["all"])
    return summary


def audit(runs, out, workers=1, arena=ARENA, oracle=primary.ORACLE, require_complete=False):
    require(workers > 0, "Expected a positive worker count")
    paths = sorted(p for p in runs.iterdir() if p.is_dir())
    groups = check_groups(map(load_run, paths), require_complete)
    check = partial(validate, arena=arena, oracle=oracle)
    if workers == 1:
        rows = list(map(check, paths))
    else:
        with ProcessPoolExecutor(max_workers=min(len(paths), workers)) as pool:
            rows = list(pool.map(check, paths))
    result = {k: sum(r[k] for r in rows) for k in TOTALS}
    result.update(cells=len(rows), groups=len(groups), coverage=groups, runs=rows,
                  complete_groups=all(not g["missing"] for g in groups),
                  scope="Frozen inputs, lookup rates, host budgets, progress, queue, action counts and "
                        "rejected final states. No verification of the new policy's forecasts or bonus formula.")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "audit.json", result)
    write_csv(out / "audit.csv", list(map(flat, rows)))
    print("Verified", len(rows), "runs,", result["jobs"], "job records,", result["rounds"], "rounds")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--oracle", type=Path, default=primary.ORACLE)
    p.add_argument("--require-complete", action="store_true", help="Require all seven policies per group")
    audit(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
