"""Verify Task 3.6 inputs, paired replays, placement budgets, work and decisions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
from fractions import Fraction
from functools import partial
import gzip
from itertools import product
from math import ceil, isclose, isfinite
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import check_pair, load_run
from task3_1_audit import audit_rows, require
from task3_2_audit import HostAudit, SPEC, phase
from task3_2_validate import code
import task3_3_audit as primary
from task3_3_load import write_csv
from task3_3_small_audit import audit_rejections
from task3_4_audit import TOTALS, flat, loads
import task3_4_decisions as decisions
from task3_5_audit import AUDITORS, NEW_PINS, PINS, payload as prior_payload, view
import task3_5_trials as trials
import task3_6_matrix as matrix


CAPACITY = 320
JOBS = 256
LOADS = {"high": 3, "stress": 6, "light": Fraction(1, 2)}
SEEDS = tuple(range(3601, 3609))
POLICIES = ("share", "joint_retry", "recover", "preview")
AUDIT_MODULES = (*AUDITORS, "task3_4_decisions", "task3_5_trials", "task3_6_audit")


def check_topology(original, derived):
    """Node aliases depend on GPU enumeration order as well as node counts."""
    full, = read_json(original)
    small, = read_json(derived)
    require(list(small) == list(full), "Changed GPU ordering")
    for gpu, spec in full.items():
        count, rem = divmod(spec["node_num"], 4)
        require(rem == 0 and type(small[gpu]["node_num"]) is int and
                small[gpu] == dict(spec, node_num=count), f"Invalid reduced topology for {gpu}")
    nodes = topology(derived)
    require(sum(k for _, k in nodes.values()) == CAPACITY, "Incorrect total cluster capacity")
    return nodes


def windows(arena):
    """Select disjoint job identities and arrival windows in source-file order."""
    root = arena / "traces"
    previous = {x["job_id"] for name in primary.TRACES.values() for x in primary.source_rows(root / name)}
    n = len(SEEDS) * JOBS
    templates = [r for r in primary.source_rows(root / "dummy_trace.csv")
                 if r["job_id"] not in previous and int(r["num_gpu"]) in (1, 2, 4)][:n]
    arrivals = [r for r in primary.source_rows(root / "simulate_trace_row.csv")
                if int(r["submission_time"]) < 1945572 and int(r["num_gpu"]) in (1, 2, 4)][:n]
    for rows in templates, arrivals:
        ids = {r["job_id"] for r in rows}
        require(len(ids) == n and not ids & previous, "Duplicate, reused or missing source job")
        previous.update(ids)
    times = [int(r["submission_time"]) for r in arrivals]
    require(times == sorted(times), "Arrival stream out of order")
    for seed, i in zip(SEEDS, range(0, n, JOBS), strict=True):
        yield seed, templates[i:i + JOBS], times[i:i + JOBS]


def derive(templates, times, load, nodes, rates):
    """Compute the compressed clock from GPU-reference work, before scheduling."""
    widths = dict(nodes.values())
    cost_ms = 0
    for row in templates:
        cards, gpu = int(row["num_gpu"]), row["gpu_type"]
        width = min(widths[gpu], cards)
        n, rem = divmod(cards, width)
        steps = int(row["num_iteration"]) // 40
        require(not rem and steps > 0, "Nonuniform reference or empty work")
        speed, _ = rates[primary.model(row)][f"{n}_{gpu}_{n}_n_{width}_d"]
        ms = 1000 * int(row["batch_size"]) / speed
        require(round(ms) > 0 and isclose(ms, round(ms), abs_tol=1e-8), "Invalid GPU oracle precision")
        cost_ms += round(ms) * cards * steps
    rounds = max(1, ceil(Fraction(cost_ms, CAPACITY * 300000) / load))
    result = []
    for src, raw in zip(templates, times, strict=True):
        after = times[0] + ceil(Fraction((raw - times[0]) * rounds * 300, times[-1] - times[0]))
        deadline = Decimal(src["deadline"]) + after - int(src["submission_time"])
        result.append(dict(src, submission_time=str(after), num_iteration=str(int(src["num_iteration"]) // 8),
                           deadline=str(deadline)))
    return result, rounds


def check_inputs(base, arena, meta, freeze, rates):
    sources = {}
    for seed, templates, times in windows(arena):
        for scenario, load in LOADS.items():
            source = matrix.inputs(base, matrix.Cell(scenario, 6, seed, "share"))
            trace, spec = source / matrix.TRACE, source / matrix.SPEC
            nodes = check_topology(arena / SPEC, spec)
            raw, length = derive(templates, times, load, nodes, rates)
            with trace.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f, strict=True)
                require(next(reader, None) == list(raw[0]), "Invalid CSV column order")
                for i, (row, expected) in enumerate(zip(reader, raw, strict=True), 1):
                    require(row == list(expected.values()), f"Changed {scenario} seed {seed} job {i}")
            record = read_json(source / "meta.json")
            fields = dict(trace_sha256=digest(trace), topology_sha256=digest(spec), rounds=length)
            for key, value in dict(fields, seed=seed, scenario=scenario, jobs=JOBS).items():
                require(record.get(key) == value, f"Input metadata mismatch {key}")
            expected = dict(fields, freeze_sha256=freeze, original_trace_sha256=meta["trace_hashes"]["philly"],
                            original_topology_sha256=meta["topology_sha256"])
            sources[scenario, seed] = raw, nodes, expected
    return sources


def check_manifest(run, cell, expected):
    m = run.manifest
    wanted = dict(expected, scenario=cell.scenario, cpu=cell.cpu, seed=cell.seed, policy=cell.policy,
                  trace_type="philly", trace_filename=matrix.TRACE, skip_rounds=0, window="custom",
                  final_state_sha256=code("task3_3_small_checked"), task33_sha256=code("task3_3_run"),
                  task36_sha256=code("task3_6_run"), matrix36_sha256=code("task3_6_matrix"))
    for field, value in wanted.items():
        require(m.get(field) == value, f"{run.name}: unexpected {field}")
    require(cell.policy in POLICIES and m.get("shadow") is False and
            not run.metrics["gpu_runtime_modules"] and m["wall_seconds"] > 0, "Unexpected replay mode")
    frozen = read_json(primary.FROZEN)
    for field in primary.CONTROLS:
        source = "original_topology_sha256" if field == "topology_sha256" else field
        require(m[source] == frozen[field], f"Changed execution setting {field}")
    for key, module in primary.CODES.items():
        field = key + "_sha256"
        applies = cell.policy != "share" or key not in ("retry", "policy")
        require(code(module) == frozen[field] and
                (m.get(field) == frozen[field] if applies else field not in m), f"Invalid {field}")
    versions = read_json(ROOT / "results/task3_5/dev/freeze.json")["versions"]
    preview = cell.policy == "preview"
    for key, module in {**PINS, **NEW_PINS}.items():
        field = key + "_sha256"
        if preview or key in PINS:
            require(m.get(field) == code(module) == versions[field], f"Changed {module}")
        else:
            require(field not in m, f"Unexpected {module} on control")
    require(m.get("move_ram") is True if preview else "move_ram" not in m, "Wrong RAM policy")


def planned(base, cache_only):
    cells = matrix.CELLS
    expected = set(product(LOADS, (3, 6), SEEDS, POLICIES))
    require(expected and len(cells) == len(expected) and set(cells) == expected, "Incomplete protocol matrix")
    paths = {matrix.folder(base, cell): cell for cell in cells}
    present = {p for p in (base / "runs").iterdir() if p.is_dir()}
    require(len(paths) == len(cells) and present <= paths.keys(), "Unexpected or ambiguous replay directory")
    if cache_only:
        # A metrics file alone can precede the final clock report and telemetry.
        paths = {p: c for p, c in paths.items() if (p / "schedule.json").is_file()
                 and (c.policy != "preview" or (p / "telemetry.json").is_file())
                 and "wall_seconds" in read_json(p / "run.json")}
        require(paths, "No finished cells")
    else:
        require(present == paths.keys(), f"Missing replays: {sorted(p.name for p in paths.keys() - present)}")
    return paths


def capacity_rows(rows, submitted, capacity, full):
    """The earlier work ledger's full-round counter is specific to 1,280 cards."""
    for row in rows:
        cards = sum(n[1] for item in row["running"] for n in item["nodes"])
        require(cards <= capacity, "Cluster GPU budget exceeded")
        full[phase(row["round"], submitted)] += cards == capacity
        yield row


def verify_execution(path, run, nodes, rates):
    m = run.manifest
    durations = read_json(path / "schedule.json")["durations_s"]
    require(len(durations) == run.metrics["rounds"] and all(isfinite(d) and d >= 0 for d in durations)
            and isclose(sum(durations), run.metrics["schedule_total_wall_s"], abs_tol=1e-6),
            "Inconsistent scheduling duration")
    swaps = read_json(path / "swap_events.json")
    require(len(swaps) == run.guards and all(e["unchanged"] and e["line"] == 835 for e in swaps),
            "Unverified swap exception")
    guard = audit_rejections(path, run, rates)
    # Preserve the actual policy in all outputs. These variants only differ
    # at decision time. The active host and retry contracts are identical.
    mode = run if m["policy"] == "share" else view(run, "joint_retry")
    actions = primary.actions(path, mode)
    host = HostAudit(mode, nodes, read_json(CATALOG), rates)
    capacity = sum(n for _, n in nodes.values())
    full = Counter()
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        items = capacity_rows(host.verify(map(loads, stream)), m["rounds"], capacity, full)
        ledger = audit_rows(run, items)
    ledger["full_rounds"] = dict(full)
    scopes = host.summary()
    require(scopes["all"]["job_rounds"] == ledger["active_job_rounds"] and
            scopes["all"]["gpu_rounds"] == sum(ledger["gpu_rounds"].values()), "Incomplete ledger")
    return dict(run=run.name, **ledger, **guard, scopes=scopes, actions=actions,
                scenario=m["scenario"], cpu=m["cpu"], ram=m["ram"], seed=m["seed"], policy=m["policy"],
                cluster_gpus=capacity, trace_type=m["trace_type"], skip_rounds=0, origin_s=run.origin,
                submission_rounds=m["rounds"], trace_sha256=m["trace_sha256"], topology_sha256=m["topology_sha256"],
                swap_exceptions=run.guards, stderr_bytes=(path / "stderr.log").stat().st_size,
                budget_violations=0, rate_mismatches=0)


def check_decisions(path, run, nodes, rates, files):
    # The older checkers verify counters and upgrade winners. Arrival logs
    # contain aggregate scores but omit the peer-progress vectors.
    previous = 0
    with gzip.open(path / "decisions.jsonl.gz", "rb") as stream:
        for d in map(loads, stream):
            t = d["round"]
            require(previous <= t < run.metrics["rounds"], "Invalid decision clock")
            previous = t
            if d["kind"] != "arrival":
                continue
            original, selected, scores = d["arena"], d["selected"], d["scores"]
            job = run.jobs[d["job"]]
            require(job["arrive_round"] <= t and run.origin + 300 * t < job["completion_time_s"]
                    and 0 <= original < len(scores) and 0 <= selected < len(scores)
                    and all(x is None or isfinite(x) for x in scores), "Invalid arrival")
            if selected != original:
                require(scores[selected] is not None and scores[original] is not None
                        and scores[selected] > scores[original] + 1e-8, "Invalid arrival reranking")
    if run.manifest["policy"] == "preview":
        # Only add the independently checked input window in this worker.
        # The 3.5 checker otherwise only knows its two Philly windows.
        with patch.dict(trials.WINDOWS, task36=(0, run.manifest["rounds"])):
            row, hashes = trials.inspect(path, "task36", nodes, rates)
    else:
        row, hashes = decisions.inspect(path, nodes, rates)
    require(all(files[k] == sha for k, sha in hashes.items()), "Changed action artifacts")
    return row


def payload(path, policy):
    return {**prior_payload(path, policy), "schedule.json": digest(path / "schedule.json")}


def validate(item, cache, rates, oracle_hash, auditors, fresh):
    path, run, nodes = item
    files = payload(path, run.manifest["policy"])
    pins = dict(artifact_sha256=files, auditors=auditors, gpu_rates_sha256=oracle_hash,
                auditor_sha256=auditors["task3_6_audit"], freeze_sha256=run.manifest["freeze_sha256"])
    dest = cache / (run.name + ".json")
    if not fresh and dest.is_file():
        old = read_json(dest)
        if old.get("run") == run.name and all(old.get(k) == v for k, v in pins.items()):
            print("Cached", run.name, flush=True)
            return old
    row = verify_execution(path, run, nodes, rates)
    row.update(**pins, decisions=check_decisions(path, run, nodes, rates, files))
    write_json(dest, row)
    print("Verified", run.name, row["rounds"], "rounds", flush=True)
    return row


def audit(base, arena, workers=1, oracle=primary.ORACLE, fresh=False, cache_only=False):
    require(workers > 0, "Use positive workers")
    protocol = matrix.verify(base, arena)
    freeze = digest(base / "freeze.json")
    meta, rates = primary.load_rates(arena, oracle)
    require(protocol["oracle"] == meta, "GPU oracle differs from frozen protocol")
    paths = planned(base, cache_only)
    sources = check_inputs(base, arena, meta, freeze, rates)
    groups, items = {}, []
    for path, cell in paths.items():
        raw, nodes, expected = sources[cell.scenario, cell.seed]
        run = load_run(path)
        check_manifest(run, cell, expected)
        require(len(run.jobs) == len(raw), f"{run.name}: dropped input jobs")
        primary.check_inputs(run, raw, nodes, rates)
        key = cell.scenario, cell.cpu, cell.seed
        check_pair(run, groups.setdefault(key, run))
        items.append((path, run, nodes))
    auditors = {name: code(name) for name in AUDIT_MODULES}
    check = partial(validate, cache=base / "ledger_cache", rates=rates, oracle_hash=meta["gpu_rates_sha256"],
                    auditors=auditors, fresh=fresh)
    if workers == 1:
        rows = list(map(check, items))
    else:
        with ProcessPoolExecutor(max_workers=min(len(items), workers)) as pool:
            rows = list(pool.map(check, items))
    if cache_only:
        print("Checked", len(rows), "cells. No aggregate published.")
        return
    require({r["run"] for r in rows} == {p.name for p in paths}, "Missing ledger")
    coverage = [dict(scenario=s, cpu=c, seed=k, present=list(POLICIES), missing=[]) for s, c, k in sorted(groups)]
    result = {k: sum(r[k] for r in rows) for k in TOTALS}
    result.update(cells=len(rows), groups=len(groups), coverage=coverage, complete_groups=True,
                  complete_matrix=True, cluster_gpus=CAPACITY, runs=rows, freeze_sha256=freeze,
                  gpu_rates_sha256=meta["gpu_rates_sha256"], auditor_sha256=auditors["task3_6_audit"],
                  scope="All policies check input assignments, host and GPU budgets, effective rates, charge, "
                        "work, queue, guard, retry accounting and logged selections. Task 3.4 controls use "
                        "the 3.4 decision checker. Preview uses the 3.5 trial checker. The audit does not "
                        "regenerate the Arena candidate sets or independently derive release and credit estimates. "
                        "Arrival scores are checked for improvements on changes. Peer vectors are not logged.")
    write_csv(base / "audit.csv", [dict(scenario=r["scenario"], cluster_gpus=r["cluster_gpus"], **flat(r))
                                   for r in rows])
    write_json(base / "audit.json", result)
    print("Verified", result["cells"], "cells,", result["jobs"], "job records,", result["rounds"], "rounds")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    parser.add_argument("--arena", type=Path, default=matrix.ARENA)
    parser.add_argument("--oracle", type=Path, default=primary.ORACLE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fresh", action="store_true", help="Recheck all selected raw ledgers")
    parser.add_argument("--cache-only", action="store_true", help="Check finished cells without publishing totals")
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
