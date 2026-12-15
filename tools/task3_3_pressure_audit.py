"""Audit the separate Helios 4x sensitivity study. Never merge into the primary matrix."""
import argparse
from dataclasses import replace
from decimal import Decimal
import gzip
import json
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import check_pair, load_run
from task3_1_audit import audit_rows, require
from task3_2_audit import ARENA, HostAudit, SPEC
from task3_2_validate import code, hashes
import task3_3_audit as primary
from task3_3_matrix import dirname, matrix


BASE = primary.BASE / "pressure"
ORIGINAL = primary.BASE / "runs"
TRACE = "helios"
FACTOR = 4
LENGTH = 71
JOBS = 438


def cells():
    return {dirname(c): c for c in matrix() if c.trace == TRACE}


def compressed(rows):
    """Reconstruct timestamps from the raw CSV independently of the stress launcher."""
    require(rows, "Empty Helios trace")
    origin = int(rows[0]["submission_time"])
    result = []
    for src in rows:
        t = int(src["submission_time"])
        # Integer ceiling division. A job exactly on a right-closed boundary
        # belongs to the previous round, including after compression.
        new = origin + (t - origin + FACTOR - 1) // FACTOR
        deadline = Decimal(src["deadline"]) + (new - t)
        result.append(dict(src, submission_time=str(new), deadline=str(deadline)))
    return result


def check_matched(run, original):
    """Match aliases, work, CPU response, template and source identity across densities."""
    require(run.name == original.name and run.manifest["policy"] == original.manifest["policy"]
            and original.manifest["trace_type"] == run.manifest["trace_type"] == TRACE
            and "arrival_factor" not in original.manifest and "pressure_sha256" not in original.manifest
            and original.manifest["rounds"] == primary.WINDOWS[TRACE][1]
            and run.manifest["rounds"] == LENGTH and run.manifest["arrival_factor"] == FACTOR,
            "Invalid primary/pressure pairing")
    # check_pair also checks job keys, origin, common settings, source hashes,
    # all immutable per-job fields, and the transformed arrival round.
    expected = replace(original, manifest=dict(original.manifest, rounds=LENGTH),
                       jobs={k: dict(j, arrive_round=j["arrive_round"] // FACTOR)
                             for k, j in original.jobs.items()})
    check_pair(run, expected)


def check_config(path, arena, meta, rates):
    run = load_run(path)
    m = run.manifest
    require(m["trace_type"] == TRACE and m["trace_filename"] == primary.TRACES[TRACE]
            and m["trace_sha256"] == meta["trace_hashes"][TRACE]
            and (m["skip_rounds"], m["rounds"], m["arrival_factor"]) == (0, LENGTH, FACTOR)
            and m["pressure_sha256"] == code("task3_3_pressure")
            and m["task33_sha256"] == code("task3_3_run"), "Invalid pressure source or transformation")
    cell = cells().get(path.name)
    require(cell is not None and (m["cpu"], m["seed"], m["policy"]) ==
            (cell.cpu, cell.seed, cell.policy), "Cell and manifest differ")
    frozen = read_json(primary.FROZEN)
    require(all(m[k] == frozen[k] for k in primary.CONTROLS), "Changed Task 3.2 configuration")
    retry = m["policy"] in ("joint_retry", "retry_only")
    for key, module in primary.CODES.items():
        field = key + "_sha256"
        applies = (key != "retry" or retry) and (key != "policy" or m["policy"] != "share")
        require(code(module) == frozen[field], f"Changed frozen component {module}")
        require((m.get(field) == frozen[field]) if applies else field not in m, f"Invalid {field}")
    require((path / "admissions.jsonl").is_file() == retry, "Wrong retry artifact set")
    require(not run.metrics["gpu_runtime_modules"] and m["wall_seconds"] > 0, "Unexpected runtime")
    swaps = read_json(path / "swap_events.json")
    require(len(swaps) == run.guards and all(e["unchanged"] and e["line"] == 835 for e in swaps),
            "Unverified swap exception")
    raw = primary.source_rows(arena / "traces" / primary.TRACES[TRACE])
    require(len(run.jobs) == len(raw) == JOBS, "Missing Helios jobs")
    primary.check_inputs(run, compressed(raw), topology(arena / SPEC), rates)
    return run


def provenance(path, run, meta):
    m = run.manifest
    return dict(run=run.name, policy=m["policy"], cpu=m["cpu"], ram=m["ram"], seed=m["seed"],
                trace_type=TRACE, skip_rounds=0, submission_rounds=LENGTH, origin_s=run.origin,
                arrival_factor=FACTOR, pressure_sha256=m["pressure_sha256"],
                swap_exceptions=run.guards, gpu_rates_sha256=meta["gpu_rates_sha256"],
                stderr_bytes=(path / "stderr.log").stat().st_size,
                actions=primary.actions(path, run), artifact_sha256=hashes(path, "retry" in m["policy"]),
                auditor_sha256=code("task3_3_pressure_audit"), primary_auditor_sha256=code("task3_3_audit"))


def validate(path, out=BASE, arena=ARENA, oracle=primary.ORACLE):
    path = Path(path)
    meta, rates = primary.load_rates(arena, oracle)
    run = check_config(path, arena, meta, rates)
    host = HostAudit(run, topology(arena / SPEC), read_json(CATALOG), rates)
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        ledger = audit_rows(run, host.verify(map(json.loads, stream)))
    scopes = host.summary()
    require(scopes["all"]["job_rounds"] == ledger["active_job_rounds"], "Missing active jobs")
    row = dict(**provenance(path, run, meta), **ledger, scopes=scopes, budget_violations=0, rate_mismatches=0)
    write_json(out / "audit" / (path.name + ".json"), row)
    print(path.name, row["rounds"], "pressure rounds verified", flush=True)
    return row


def merge(runs=BASE / "runs", out=BASE, arena=ARENA, oracle=primary.ORACLE, original=ORIGINAL):
    planned = cells()
    require({p.name for p in runs.iterdir() if p.is_dir()} == planned.keys(), "Incomplete pressure matrix")
    meta, rates = primary.load_rates(arena, oracle)
    rows, pairs = [], {}
    for name, cell in planned.items():
        path = runs / name
        run = check_config(path, arena, meta, rates)
        group = cell.cpu, cell.seed
        if group in pairs:
            check_pair(run, pairs[group])
        else:
            pairs[group] = run
        control = primary.check_config(original / name, arena, meta, rates)
        check_matched(run, control)
        row = read_json(out / "audit" / (name + ".json"))
        require(all(row[k] == v for k, v in provenance(path, run, meta).items()), "Stale pressure audit")
        require(row["jobs"] == len(run.jobs) and row["rounds"] == run.metrics["rounds"]
                and not row["budget_violations"] and not row["rate_mismatches"], "Audit result mismatch")
        row.update(matched_primary_jobs=len(control.jobs),
                   primary_jobs_sha256=digest(original / name / "jobs.json"),
                   primary_manifest_sha256=digest(original / name / "run.json"))
        rows.append(row)
    result = {k: sum(r[k] for r in rows) for k in primary.TOTALS + ("matched_primary_jobs",)}
    result.update(cells=len(rows), runs=rows, arrival_factor=FACTOR, supplemental=True)
    write_json(out / "audit.json", result)
    print("Verified pressure matrix", len(rows), "runs,", result["matched_primary_jobs"], "matched job records")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=BASE / "runs")
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--oracle", type=Path, default=primary.ORACLE)
    p.add_argument("--original", type=Path, default=ORIGINAL)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--cells", nargs="+", choices=list(cells()))
    group.add_argument("--merge", action="store_true", help="Recheck hashes and match uncompressed inputs")
    args = p.parse_args()
    if not args.merge:
        for name in args.cells or cells():
            validate(args.runs / name, args.out, args.arena, args.oracle)
    if not args.cells:
        merge(args.runs, args.out, args.arena, args.oracle, args.original)


if __name__ == "__main__":
    main()
