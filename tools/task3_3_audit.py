"""Verify Task 3.3 replay inputs, decisions, active resource contracts, and drained work."""
import argparse
import csv
import gzip
import json
from math import isclose
import os
from pathlib import Path
import sys

from task2_8_prepare import ROOT, digest, read_json, require_checkout, write_json
from task2_8_run_arena import OFFICIAL_DB, DB_SHA256
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import assign_classes
from task3_1_analysis import check_pair, load_run
from task3_1_audit import audit_rows, require
from task3_2_audit import ARENA, HostAudit, ORACLE as OLD, SPEC
from task3_2_validate import check_actions, code, hashes

BASE = ROOT / "results/task3_3"
ORACLE = BASE / "oracle"
TRACES = dict(philly="simulate_trace_philly.csv", helios="simulate_trace_venus.csv",
              pai="simulate_trace_pai.csv")
POLICIES = ("share", "host_rank", "joint_retry", "retry_only")
WINDOWS = dict(philly=(2000, 3716), helios=(0, 282), pai=(0, 327))
POWERS = (1, 2, 4, 8, 16)


def source_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def model(row):
    return row["model_name"].replace("__", "_") + "_" + row["batch_size"]


def inputs(arena):
    catalog = read_json(CATALOG)
    require(digest(arena / OFFICIAL_DB) == DB_SHA256, "Unexpected Arena pickle")
    return dict(arena_commit=catalog["arena_commit"], arena_db_sha256=DB_SHA256,
                catalog_sha256=digest(CATALOG), topology_sha256=digest(arena / SPEC),
                query_sha256=digest(arena / "db_querier.py"),
                trace_hashes={k: digest(arena / "traces" / name) for k, name in TRACES.items()})


def build_oracle(arena=ARENA, out=ORACLE):
    """Standalone CLI task. Query all relevant models, without instantiating a simulator."""
    arena = arena.resolve()
    sources = inputs(arena)
    require_checkout(arena, sources["arena_commit"])
    for key in list(os.environ):
        if key.startswith("CRIUS_") or key in ("SCHED_POLICY", "DOWNGRADE_MAX_DEPTH"):
            del os.environ[key]
    os.environ["CRIUS_PROF_DB_PATH"] = str(arena / OFFICIAL_DB)
    sys.path.insert(0, str(arena))
    from db_querier import DatabaseQuerier, QueryConfigs
    from macro.macro_def import PREC
    require(Path(sys.modules["db_querier"].__file__).resolve() == arena / "db_querier.py",
            "Unexpected database module")
    db = DatabaseQuerier()
    specs = dict(topology(arena / SPEC).values())
    records = {model(x): x for name in TRACES.values() for x in source_rows(arena / "traces" / name)}
    exact = {(r["model_key"], r["device_key"]) for r in read_json(CATALOG)["optimal"]}
    rates = {}
    for key, row in sorted(records.items()):
        family, params = row["model_name"].split("__")
        batch = int(row["batch_size"])
        values = rates[key] = {}
        for gpu, capacity in specs.items():
            for count in POWERS:
                for width in POWERS:
                    if width > min(count, capacity):
                        continue
                    n = count // width
                    conf = QueryConfigs(n, width, gpu, family, params, batch, only_opt=True)
                    ok, throughput, _ = db.query_db(conf, force_opt=True)
                    if ok:
                        seconds = round(batch / throughput, PREC)
                        require(0 < seconds < 1e9, "Invalid GPU oracle rate")
                        device = f"{n}_{gpu}_{n}_n_{width}_d"
                        values[device] = [batch / seconds, (key, device) in exact]
        require(values, f"No GPU performance entries for {key}")
    old = read_json(OLD / "gpu_rates.json")
    require(all(rates.get(k) == v for k, v in old.items()), "Disagreement with the Task 3.0 GPU oracle")
    destination = out / "gpu_rates.json"
    write_json(destination, rates)
    sources.update(gpu_rates_sha256=digest(destination), models=len(rates),
                   entries=sum(map(len, rates.values())), old_models=len(old),
                   old_entries=sum(map(len, old.values())), added_models=sorted(rates.keys() - old.keys()))
    write_json(out / "run.json", sources)
    print(f"{sources['models']} models, {sources['entries']} layouts. Added {sources['added_models']}")


def load_rates(arena, oracle):
    meta = read_json(oracle / "run.json")
    require(all(meta[k] == v for k, v in inputs(arena).items()), "GPU oracle input mismatch")
    path = oracle / "gpu_rates.json"
    require(meta["gpu_rates_sha256"] == digest(path), "Changed GPU oracle")
    return meta, read_json(path)


FROZEN = ROOT / "results/task3_2/runs/r1440_c6_m62p5_s2901_joint_retry/run.json"
CODES = {"executor": "task2_9_simulate", "fast": "task3_0_fast", "fast_extra": "task3_0_fast_extra",
         "guard": "task3_0_guarded", "launcher": "task3_1_run", "policy": "task3_1_policy",
         "diagnostic": "task3_1_rank", "allocator": "task3_2_allocate", "task32": "task3_2_run",
         "retry": "task3_2_retry"}
CONTROLS = ("execution_policy", "fast", "fast_quiet", "input_map", "overhead", "percent", "ram",
            "supply", "max_drain_rounds", "min_rate_ratio", "arena_commit", "arena_db_sha256",
            "catalog_sha256", "topology_sha256")
TOTALS = ("jobs", "rounds", "active_job_rounds", "queued_job_rounds", "swap_exceptions",
          "stderr_bytes", "budget_violations", "rate_mismatches")


def window(rows, skip, length):
    """Match TraceManager's inclusive interval end and preserve its CSV order."""
    require(rows and skip >= 0 and length > 0, "Empty or invalid trace window")
    start = int(rows[0]["submission_time"])
    current = 0
    jobs = {}
    seen = set()
    for i, rec in enumerate(rows, 1):
        rel = int(rec["submission_time"]) - start
        # Once the reader has advanced to a later chunk, out-of-order entries
        # stay there. PAI contains inversions. Never sort or discard those rows.
        current = max(current, (rel - 1) // 300)
        if skip <= current < skip + length:
            require(rec["job_id"] not in seen, "Duplicate trace identity")
            seen.add(rec["job_id"])
            jobs[f"job_{i:0{len(str(len(rows)))}d}"] = (current - skip, rec)
    require(jobs and current + 1 >= skip + length, "Trace does not cover the requested window")
    return start + skip * 300, jobs


def check_inputs(run, raw, nodes, rates):
    m = run.manifest
    origin, arrivals = window(raw, m["skip_rounds"], m["rounds"])
    require(origin == run.origin and run.jobs.keys() == arrivals.keys(), "Arrival window or job set mismatch")
    capacities = dict(nodes.values())
    expected = {}
    for alias, (arrive, src) in arrivals.items():
        j = run.jobs[alias]
        cards = int(src["num_gpu"])
        gpu = src["gpu_type"]
        width = min(cards, capacities[gpu])
        n = cards // width
        key = f"{n}_{gpu}_{n}_n_{width}_d"
        mk = model(src)
        # The native requested configuration exists for all three windows,
        # sometimes via Arena's internal best-locality or model-size fallback.
        require(key in rates.get(mk, {}), f"Unverified reference layout for {alias}")
        throughput, direct = rates[mk][key]
        batch, work = int(src["batch_size"]), int(src["num_iteration"]) // 5
        family = src["model_name"].split("__")[0]
        fields = dict(arrive_round=arrive, batch=batch, input_iter=work, model_key=mk,
                      family=family, requested_gpus=cards, reference_device_key=key,
                      reference_source="requested_official_exact" if direct else "requested_native_fallback")
        require(all(j[k] == v for k, v in fields.items()), f"Trace input mismatch for {alias}")
        seconds = round(batch / throughput, 3)
        require(isclose(j["reference_seconds"], seconds * work, rel_tol=1e-12) and
                isclose(j["k_samples_per_s"], m["supply"] * batch / seconds, rel_tol=1e-12),
                f"Reference speed mismatch for {alias}")
        # Use the original key for the random ordering's tie break, exactly as
        # the executor does before replacing job identifiers in exported logs.
        expected[src["job_id"]] = dict(fields, reference_seconds=seconds * work)
    assign_classes(expected, m["percent"], m["seed"])
    require(all(run.jobs[k]["template"] == expected[src["job_id"]]["template"]
                for k, (_, src) in arrivals.items()),
            "Template assignment mismatch")


def check_config(path, arena, meta, rates):
    run = load_run(path)
    m = run.manifest
    trace = m["trace_type"]
    require(trace in TRACES and m["trace_filename"] == TRACES[trace] and
            (m["skip_rounds"], m["rounds"]) == WINDOWS[trace] and
            m["trace_sha256"] == meta["trace_hashes"][trace], "Trace or window mismatch")
    frozen = read_json(FROZEN)
    require(m["policy"] in POLICIES and m["cpu"] in (3, 6) and
            all(m[k] == frozen[k] for k in CONTROLS), "Changed Task 3.2 configuration")
    require(path.name == f"{trace}_c{m['cpu']}_s{m['seed']}_{m['policy']}", "Cell and manifest differ")
    require(m["task33_sha256"] == code("task3_3_run"), "Changed Task 3.3 launcher")
    retry = m["policy"] in ("retry_only", "joint_retry")
    for key, module in CODES.items():
        field = key + "_sha256"
        applies = (key != "retry" or retry) and (key != "policy" or m["policy"] != "share")
        require(code(module) == frozen[field], f"Changed frozen component {module}")
        require((m.get(field) == frozen[field]) if applies else field not in m, f"Invalid {field}")
    require((path / "admissions.jsonl").is_file() == retry, "Wrong retry artifact set")
    require(not run.metrics["gpu_runtime_modules"] and m["wall_seconds"] > 0, "Unexpected runtime")
    swaps = read_json(path / "swap_events.json")
    require(len(swaps) == run.guards and all(e["unchanged"] and e["line"] == 835 for e in swaps),
            "Unverified swap exception")
    check_inputs(run, source_rows(arena / "traces" / TRACES[trace]), topology(arena / SPEC), rates)
    return run


def actions(path, run):
    if run.manifest["policy"] == "share":
        with gzip.open(path / "decisions.jsonl.gz", "rb") as stream:
            require(not stream.read(1) and not read_json(path / "policy.json"), "Unexpected Share reranking")
    return check_actions(path, run)


def validate(path, out=BASE, arena=ARENA, oracle=ORACLE):
    path = Path(path)
    meta, rates = load_rates(arena, oracle)
    run = check_config(path, arena, meta, rates)
    m = run.manifest
    logs = actions(path, run)
    host = HostAudit(run, topology(arena / SPEC), read_json(CATALOG), rates)
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        ledger = audit_rows(run, host.verify(map(json.loads, stream)))
    scopes = host.summary()
    require(scopes["all"]["job_rounds"] == ledger["active_job_rounds"], "Missing active jobs")
    row = dict(run=run.name, **ledger, scopes=scopes, policy=m["policy"], cpu=m["cpu"], ram=m["ram"],
               seed=m["seed"], swap_exceptions=run.guards, trace_type=m["trace_type"],
               skip_rounds=m["skip_rounds"], submission_rounds=m["rounds"], origin_s=run.origin,
               gpu_rates_sha256=meta["gpu_rates_sha256"], stderr_bytes=(path / "stderr.log").stat().st_size,
               budget_violations=0, rate_mismatches=0, actions=logs,
               artifact_sha256=hashes(path, "retry" in m["policy"]),
               auditor_sha256=code("task3_3_audit"))
    write_json(out / "audit" / (path.name + ".json"), row)
    print(path.name, row["rounds"], "rounds verified", flush=True)
    return row


def merge(runs=BASE / "runs", out=BASE, arena=ARENA, oracle=ORACLE):
    from task3_3_matrix import dirname, matrix
    cells = {dirname(c): c for c in matrix()}
    require({p.name for p in runs.iterdir() if p.is_dir()} == cells.keys(), "Incomplete or unexpected matrix")
    rows, pairs = [], {}
    meta, rates = load_rates(arena, oracle)
    for name, cell in cells.items():
        path = runs / name
        run = check_config(path, arena, meta, rates)
        m = run.manifest
        require((m["trace_type"], m["cpu"], m["seed"], m["policy"]) ==
                (cell.trace, cell.cpu, cell.seed, cell.policy), "Cell and manifest differ")
        group = (cell.trace, cell.cpu, cell.seed)
        if group in pairs:
            check_pair(run, pairs[group])
        else:
            pairs[group] = run
        row = read_json(out / "audit" / (name + ".json"))
        require(row["run"] == name and row["auditor_sha256"] == code("task3_3_audit")
                and row["gpu_rates_sha256"] == meta["gpu_rates_sha256"]
                and row["artifact_sha256"] == hashes(path, "retry" in m["policy"]), "Stale audit")
        require(row["actions"] == actions(path, run), "Decision log mismatch")
        require(row["jobs"] == len(run.jobs) and row["rounds"] == run.metrics["rounds"]
                and row["swap_exceptions"] == run.guards and not row["budget_violations"]
                and not row["rate_mismatches"], "Audit result mismatch")
        rows.append(row)
    result = {k: sum(r[k] for r in rows) for k in TOTALS}
    result.update(cells=len(rows), runs=rows)
    write_json(out / "audit.json", result)
    print("Verified matrix", result["cells"], "runs", result["jobs"], "jobs", result["rounds"], "rounds")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--runs", type=Path, default=BASE / "runs")
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--oracle", type=Path, default=ORACLE)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--cells", nargs="+")
    group.add_argument("--merge", action="store_true", help="Combine existing per-run audits and verify hashes")
    group.add_argument("--build-oracle", action="store_true", help="Regenerate the static GPU table")
    args = p.parse_args()
    if args.build_oracle:
        return build_oracle(args.arena, args.oracle)
    from task3_3_matrix import dirname, matrix
    if not args.merge:
        names = [dirname(c) for c in matrix()]
        for name in args.cells or names:
            if name not in names:
                p.error(f"Unknown cell {name}")
            validate(args.runs / name, args.out, args.arena, args.oracle)
    if not args.cells:
        merge(args.runs, args.out, args.arena, args.oracle)


if __name__ == "__main__":
    main()
