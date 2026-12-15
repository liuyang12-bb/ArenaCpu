"""Independently audit the 320-GPU Helios small-job sensitivity experiments."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import check_pair, load_run
from task3_1_audit import audit_rows, require
from task3_2_audit import ARENA, HostAudit, SPEC, phase
from task3_2_validate import code, hashes
import task3_3_audit as primary


BASE = primary.BASE / "small_checked"
FACTORS = (1, 4, 8)
SEEDS = range(3311, 3316)
TRACE = "helios"
FILENAME = primary.TRACES[TRACE]
JOBS = 256
CAPACITY = 320


def expected_rows(source, factor):
    """Preserve the original order and translate each deadline by an exact integer."""
    require(factor in FACTORS, "Unexpected arrival factor")
    kept = [r for r in source if int(r["num_gpu"]) <= 4]
    require(len(kept) == JOBS, "Unexpected Helios small-job count")
    origin = int(kept[0]["submission_time"])
    result = []
    for row in kept:
        before = int(row["submission_time"])
        after = origin + (before - origin + factor - 1) // factor
        deadline = Decimal(row["deadline"]) + (after - before)
        result.append(dict(row, submission_time=str(after), deadline=str(deadline)))
    return result


def check_derived(directory, factor, arena, meta):
    """Verify the positional CSV and the node enumeration independently of the launcher."""
    trace = directory / FILENAME
    spec = directory / SPEC.name
    original = primary.source_rows(arena / "traces" / FILENAME)
    rows = expected_rows(original, factor)
    with trace.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        require(next(reader, None) == list(original[0]), "Changed Helios column order")
        for i, (actual, expected) in enumerate(zip(reader, rows, strict=True), 1):
            require(actual == list(expected.values()), f"Changed Helios content or order at job {i}")
    origin = int(rows[0]["submission_time"])
    # TraceManager includes submissions exactly at the right boundary of each interval.
    span = max(int(r["submission_time"]) for r in rows) - origin
    length = max(1, (span + 299) // 300)

    full, = read_json(arena / SPEC)
    reduced, = read_json(spec)
    require(list(full) == list(reduced), "Changed GPU type order in reduced topology")
    for gpu, config in full.items():
        n, remainder = divmod(config["node_num"], 4)
        require(not remainder and reduced[gpu] == dict(config, node_num=n)
                and type(reduced[gpu]["node_num"]) is int, f"Invalid reduced {gpu} node count")
    nodes = topology(spec)
    require(sum(width for _, width in nodes.values()) == CAPACITY, "Expected 320 GPUs")
    expected = dict(trace_type=TRACE, trace_filename=FILENAME, arrival_factor=factor,
                    skip_rounds=0, rounds=length, cpu=6, topology_sha256=digest(spec),
                    trace_sha256=digest(trace), original_topology_sha256=meta["topology_sha256"],
                    original_trace_sha256=meta["trace_hashes"][TRACE],
                    small_sha256=code("task3_3_small"), task33_sha256=code("task3_3_run"))
    return rows, nodes, expected


def check_config(path, seed, policy, expected, rows, nodes, rates):
    run = load_run(path)
    m = run.manifest
    for k, value in dict(expected, seed=seed, policy=policy).items():
        require(m.get(k) == value, f"{run.name}: unexpected {k}")
    frozen = read_json(primary.FROZEN)
    for k in primary.CONTROLS:
        field = "original_topology_sha256" if k == "topology_sha256" else k
        require(m[field] == frozen[k], f"{run.name}: changed frozen {k}")
    retry = policy in ("joint_retry", "retry_only")
    for key, module in primary.CODES.items():
        field = key + "_sha256"
        applies = (key != "retry" or retry) and (key != "policy" or policy != "share")
        require(code(module) == frozen[field], f"Changed frozen component {module}")
        require((m.get(field) == frozen[field]) if applies else field not in m, f"Invalid {field}")
    require((path / "admissions.jsonl").is_file() == retry, "Wrong retry artifact set")
    require(not run.metrics["gpu_runtime_modules"] and m["wall_seconds"] > 0, "Unexpected runtime")
    swaps = read_json(path / "swap_events.json")
    require(len(swaps) == run.guards and all(e["unchanged"] and e["line"] == 835 for e in swaps),
            "Unverified swap exception")
    require(len(run.jobs) == JOBS, "Missing small jobs")
    primary.check_inputs(run, rows, nodes, rates)
    return run


def capacity_rows(rows, submitted, full):
    # The historical ledger uses 1280 GPUs. Recompute saturation for this topology.
    for row in rows:
        cards = sum(k for job in row["running"] for _, k, _, _ in job["nodes"])
        require(cards <= CAPACITY, f"Cluster capacity exceeded at round {row['round']}")
        full[phase(row["round"], submitted)] += cards == CAPACITY
        yield row


def audit_rejections(path, run, rates):
    m = run.manifest
    log = path / "rejections.json"
    if "final_state_sha256" not in m:
        require(not log.exists(), "Unexpected final-state check")
        return dict(final_state_sha256=None, invalid_candidates=0, rejection_log_sha256=None)
    events = read_json(log)
    require(code("task3_3_small_checked") == m["final_state_sha256"]
            and len(events) == m["invalid_candidates"], "Wrong final-state check or counter")
    for event in events:
        latest = {}
        for kind, job, *args in event["changes"]:
            require(job in run.jobs and kind in ("shrinked", "hardware_type_changed"), "Unknown change")
            gpu, width = (args[0], args[4]) if kind == "shrinked" else (args[3], args[5])
            layout = f"{len(width)}_{gpu}_{len(width)}_n_{width[0]}_d"
            latest[job] = layout not in rates[run.jobs[job]["model_key"]]
        require(len(latest) < len(event["changes"]) and any(latest.values()),
                "Rejected plan has no infeasible final state in the GPU oracle")
    return dict(final_state_sha256=m["final_state_sha256"], invalid_candidates=len(events),
                rejection_log_sha256=digest(log))


def audit_run(path, run, nodes, rates, meta):
    m = run.manifest
    host = HostAudit(run, nodes, read_json(CATALOG), rates)
    full = Counter()
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        checked = capacity_rows(host.verify(map(json.loads, stream)), m["rounds"], full)
        ledger = audit_rows(run, checked)
    ledger["full_rounds"] = dict(full)
    scopes = host.summary()
    require(scopes["all"]["job_rounds"] == ledger["active_job_rounds"] and
            scopes["all"]["gpu_rounds"] == sum(ledger["gpu_rounds"].values()), "Incomplete ledger")
    return dict(run=run.name, **ledger, **audit_rejections(path, run, rates),
                scopes=scopes, policy=m["policy"], cpu=m["cpu"], ram=m["ram"],
                seed=m["seed"], trace_type=TRACE, skip_rounds=0, submission_rounds=m["rounds"],
                arrival_factor=m["arrival_factor"], cluster_gpus=CAPACITY, origin_s=run.origin,
                small_sha256=m["small_sha256"], trace_sha256=m["trace_sha256"],
                topology_sha256=m["topology_sha256"], original_trace_sha256=m["original_trace_sha256"],
                original_topology_sha256=m["original_topology_sha256"], swap_exceptions=run.guards,
                gpu_rates_sha256=meta["gpu_rates_sha256"], stderr_bytes=(path / "stderr.log").stat().st_size,
                budget_violations=0, rate_mismatches=0, actions=primary.actions(path, run),
                artifact_sha256=hashes(path, "retry" in m["policy"]),
                auditor_sha256=code("task3_3_small_audit"), primary_auditor_sha256=code("task3_3_audit"))


def audit_factor(factor, out=BASE, arena=ARENA, oracle=primary.ORACLE):
    root = out / f"x{factor}"
    meta, rates = primary.load_rates(arena, oracle)
    rows, nodes, expected = check_derived(root / "inputs", factor, arena, meta)
    planned = {f"helios_c6_s{s}_{p}": (s, p) for s in SEEDS for p in primary.POLICIES}
    runs = root / "runs"
    require({p.name for p in runs.iterdir() if p.is_dir()} == planned.keys(),
            f"Incomplete or unexpected x{factor} matrix")
    controls, reports = {}, []
    for name, (seed, policy) in planned.items():
        path = runs / name
        run = check_config(path, seed, policy, expected, rows, nodes, rates)
        if policy == "share":
            controls[seed] = run
        else:
            check_pair(run, controls[seed])
        row = audit_run(path, run, nodes, rates, meta)
        write_json(root / "audit" / (name + ".json"), row)
        reports.append(row)
        print(f"x{factor}", name, row["rounds"], "rounds verified", flush=True)
    require(len({r["final_state_sha256"] for r in reports}) == 1, "Different final checks")
    result = {k: sum(r[k] for r in reports) for k in primary.TOTALS + ("invalid_candidates",)}
    result.update(cells=len(reports), runs=reports, arrival_factor=factor, cluster_gpus=CAPACITY,
                  submission_rounds=expected["rounds"], supplemental=True)
    write_json(root / "audit.json", result)
    print(f"Verified x{factor}", len(reports), "runs,", result["jobs"], "jobs,", result["rounds"], "rounds")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--factor", type=int, choices=FACTORS)
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--oracle", type=Path, default=primary.ORACLE)
    args = p.parse_args()
    for factor in FACTORS if args.factor is None else (args.factor,):
        audit_factor(factor, args.out, args.arena, args.oracle)


if __name__ == "__main__":
    main()
