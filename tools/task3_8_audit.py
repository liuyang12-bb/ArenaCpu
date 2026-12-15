"""Replay the Task 3.8 execution ledger independently from the diagnostic scheduler."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from math import ceil, fsum, isclose, isfinite
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_profiles import CATALOG
from task3_1_analysis import INPUTS, check_pair, load_run, signature
from task3_1_audit import require
from task3_2_validate import code
import task3_3_audit as primary
from task3_3_load import write_csv
from task3_4_audit import loads
import task3_7_audit as previous
import task3_7_matrix as archive
import task3_8_matrix as matrix


PERIOD, RAM = 300, 62.5
PINNED = ("jobs.json", "run.json", "metrics.json", "rounds.jsonl.gz", "schedule.json", "policy.json")
GROUPS = ((90, 3, 6), (30, 3, 6), (90, 3, 3), (90, 6, 6))
POLICIES = ("joint", "gpu", "shared", "fixed_ram", "fixed_type", "fixed_width", "uniform")
SEEDS = tuple(range(3701, 3709))


def check_value(value, expected, field):
    require(type(value) in (float, int) and isfinite(value) and
            isclose(value, expected, rel_tol=1e-10, abs_tol=1e-8), f"Inconsistent {field}")


def baseline_sources(base, arena, frozen):
    """Pin the earlier audit and reconstruct its inputs from the original arrival stream."""
    design = read_json(base / "freeze.json")
    freeze = digest(base / "freeze.json")
    require(frozen["previous_freeze_sha256"] == freeze and
            frozen["previous_audit_sha256"] == digest(base / "audit.json"), "Task 3.7 files changed")
    meta, rates = primary.load_rates(arena, primary.ORACLE)
    report = read_json(base / "audit.json")
    require(meta == design["oracle"] and report["gpu_rates_sha256"] == meta["gpu_rates_sha256"]
            and meta["catalog_sha256"] == digest(CATALOG), "Stale GPU or host profiles")
    require(report["complete_matrix"] and report["complete_groups"] and report["freeze_sha256"] == freeze
            and not report["budget_violations"] and not report["rate_mismatches"]
            and not report["capped_violations"] and report["auditor_sha256"] == code("task3_7_audit"),
            "Stale or failed Task 3.7 audit")
    records = {r["run"]: r for r in report["runs"]}
    require(set(records) == {archive.folder(base, c).name for c in archive.CELLS}
            and len(records) == report["cells"] == len(report["runs"]), "Missing or duplicate Task 3.7 cell")
    sources = previous.check_inputs(base, arena, meta, freeze, rates, design)
    return records, sources, rates


def baseline_run(base, cell, records, source, rates):
    path = archive.folder(base, cell)
    row = records[path.name]
    hashes = {name: digest(path / name) for name in PINNED}
    require(all(row["artifact_sha256"][key] == value for key, value in hashes.items()),
            f"{path.name}: changed Task 3.7 artifacts")
    raw, nodes, labels, expected = source
    require(row["freeze_sha256"] == expected["freeze_sha256"] and not row["budget_violations"]
            and not row["rate_mismatches"] and signature(row, cell._fields) == tuple(cell),
            f"{path.name}: stale Task 3.7 conditions")
    run = load_run(path)
    previous.check_manifest(run, cell, expected)
    previous.check_jobs(run, raw, nodes, labels, rates)
    return run, hashes


def host_rate(job, placement, catalog):
    """Recompute the per-card supply and bottleneck without calling the execution model."""
    cards = sum(x[1] for x in placement)
    table = catalog["templates"][job["template"]]["fractions"]
    limits = []
    for _, width, cores, ram in placement:
        i = bisect_right(catalog["cpu_per_gpu"], cores / width + 1e-9) - 1
        j = bisect_right(catalog["ram_gb_per_gpu"], ram / width + 1e-9) - 1
        require(i >= 0 and j >= 0, "Below the host profile grid")
        limits.append(job["k_samples_per_s"] * width / job["requested_gpus"] * table[i][j] / (width/cards))
    return min(limits)


def valid_number(x):
    return type(x) in (float, int) and isfinite(x)


def same_inputs(rows, originals):
    jobs = {r["job"]: r for r in rows}
    require(len(jobs) == len(rows) == len(originals) and jobs.keys() == originals.keys(), "Wrong job population")
    for uid, r in jobs.items():
        old = originals[uid]
        require(signature(old, INPUTS) == signature(r, INPUTS), f"Changed input for {uid}")
    return jobs


def resources(active, jobs, nodes, rates, catalog, cpu, policy):
    """Check realized placements, per-node quotas, GPU evidence and bottleneck rates."""
    used = defaultdict(lambda: [0, 0., 0.])
    layouts, service = {}, {}
    for entry in active:
        uid, gpu, allocation = entry["job"], entry["gpu"], entry["nodes"]
        require(uid in jobs and uid not in layouts and allocation, "Missing or duplicate running job")
        ids = set()
        count = 0
        for node, width, c, m in allocation:
            require(node in nodes and node not in ids and nodes[node][0] == gpu, "Mixed or invalid nodes")
            ids.add(node)
            require(type(width) is int and 0 < width <= nodes[node][1] and valid_number(c) and valid_number(m)
                    and c >= width - 1e-8 and m >= RAM * width - 1e-8, "Invalid CPU, RAM or card quota")
            count += width
            totals = used[node]
            totals[0] += width
            totals[1] += c
            totals[2] += m
        require(count in (1, 2, 4, 8, 16) and all(w == min(count, nodes[n][1]) for n, w, *_ in allocation),
                "Invalid locality or width")
        if policy == "fixed_width":
            require(count == jobs[uid]["requested_gpus"], "Changed fixed GPU count")
        if policy == "fixed_type":
            require(gpu == jobs[uid]["reference_device_key"].split("_")[1], "Changed fixed GPU type")
        layouts[uid] = (gpu, tuple(sorted((n, w) for n, w, *_ in allocation)))
    for node, (g, c, m) in used.items():
        width = nodes[node][1]
        require(g <= width and c <= cpu * width + 1e-8 and m <= RAM * width + 1e-8, f"Overcommitted {node}")
    for entry in active:
        uid = entry["job"]
        gpu, placement = layouts[uid]
        for node, width, c, m in entry["nodes"]:
            share = nodes[node][1] * width / used[node][0]
            if policy in ("gpu", "shared"):
                check_value(c, share * cpu, "shared CPU")
            if policy in ("gpu", "shared", "fixed_ram"):
                check_value(m, share * RAM, "shared RAM")
        r = jobs[uid]
        n = len(placement)
        device = f"{n}_{gpu}_{n}_n_{placement[0][1]}_d"
        table = rates.get(r["model_key"], {})
        require(device in table, f"Unverified GPU layout {device}")
        g_rate, exact = table[device]
        require(entry["evidence"] == ("exact" if exact else "native_fallback"), "Wrong rate evidence")
        check_value(entry["gpu_samples_per_s"], g_rate, "GPU rate")
        rate = min(g_rate, host_rate(r, entry["nodes"], catalog))
        require(rate > 0, "Nonpositive service rate")
        check_value(entry["effective_samples_per_s"], rate, "effective rate")
        service[uid] = rate
    return layouts, service


def ledger(rows, jobs, origin, nodes, rates, catalog, cpu, policy):
    """Reconstruct current arrivals, pending time and completion from each 300-second interval."""
    first, done, previous_layout, last_rate = {}, {}, {}, {}
    waits, active, changes, evidence = Counter(), Counter(), Counter(), Counter()
    remaining = {k: float(r["input_iter"]) for k, r in jobs.items()}
    work = sum(r["input_iter"] for r in jobs.values())
    delivered, elapsed, charged, solves = 0., 0, 0, 0
    arrivals = {job["arrive_round"] for job in jobs.values()}
    previous_contracts = {}
    released = False
    for t, row in enumerate(rows):
        require(type(row["round"]) is int and row["round"] == t
                and row["interval_start_s"] == origin + PERIOD * t, "Invalid round clock")
        require(len(done) < len(jobs), "Extra round after final completion")
        waiting = set(row["pending"])
        layouts, service = resources(row["running"], jobs, nodes, rates, catalog, cpu, policy)
        expected = {k for k, j in jobs.items() if j["arrive_round"] <= t and k not in done}
        require(len(waiting) == len(row["pending"]) and not waiting.intersection(layouts)
                and waiting.union(layouts) == expected, "Missing, duplicate or out-of-lifetime job")
        require(not expected or layouts, "No service while jobs are present")
        contracts = {entry["job"]: (entry["gpu"], entry["nodes"]) for entry in row["running"]}
        if t not in arrivals and not released:
            require(contracts == previous_contracts, "Placement or quota change without scheduling event")
        elif expected:
            solves += 1
        released = False
        previous_contracts = contracts
        waits.update(waiting)
        for entry in row["running"]:
            uid = entry["job"]
            rate = service[uid] / jobs[uid]["batch"]
            first.setdefault(uid, t)
            last_rate[uid] = rate
            active[uid] += 1
            changed = previous_layout.get(uid) != layouts[uid]
            require(entry["changed"] is changed, f"Incorrect reconfiguration flag for {uid}")
            changes[uid] += changed
            cards = sum(width for _, width in layouts[uid][1])
            evidence[entry["evidence"]] += cards
            charge = min(40, 10 * cards) if changed else 0
            charged += charge
            check_value(entry["remaining_iterations"], remaining[uid], "remaining work")
            step = rate * (PERIOD - charge)
            delivered += min(step, remaining[uid])
            remaining[uid] = max(0., remaining[uid] - step)
            if remaining[uid] < 1e-7:
                remaining[uid] = 0.
                done[uid] = t + 1
                released = True
        previous_layout = layouts
        elapsed += 1
    require(len(done) == len(jobs) and all(v == 0 for v in remaining.values()), "Incomplete drain")
    require(isclose(delivered, work, rel_tol=1e-10, abs_tol=1e-7 * len(jobs)), "Iteration conservation error")
    for uid, r in jobs.items():
        age = done[uid] - r["arrive_round"]
        require(active[uid] + waits[uid] == age and r["start_time_s"] == origin + first[uid] * PERIOD
                and r["completion_time_s"] == origin + done[uid] * PERIOD
                and r["queue_s"] == waits[uid] * PERIOD and r["jct_s"] == age * PERIOD
                and r["remaining_iterations"] == 0 and r["changes"] == changes[uid],
                f"Job accounting mismatch for {uid}")
        if "debt_s" in r:
            require(r["debt_s"] == 0, "Unpaid change debt")
        if "rate_iterations_per_s" in r:
            check_value(r["rate_iterations_per_s"], last_rate[uid], "final iterations/s")
    return dict(jobs=len(jobs), rounds=elapsed, active_job_rounds=sum(active.values()),
                queued_job_rounds=sum(waits.values()), changes=sum(changes.values()), charge_s=charged,
                gpu_rounds=sum(evidence.values()), gpu_rounds_by_lookup=dict(evidence), work_iterations=work,
                solves=solves)


def check_metrics(metrics, jobs, ledger_totals):
    n = len(jobs)
    jct = sorted(j["jct_s"] for j in jobs.values())
    wait = sorted(j["queue_s"] for j in jobs.values())
    require(metrics["submitted"] == metrics["completed"] == n > 0 and metrics["rounds"] == ledger_totals["rounds"]
            and metrics.get("stop_reason", "drained") == "drained", "Wrong run size or stop reason")
    k = ceil(.95*n) - 1
    for field, value in (("mean_jct_s", fsum(jct)/n), ("p95_jct_s", jct[k]), ("mean_queue_s", fsum(wait)/n)):
        check_value(metrics[field], value, field)
    expected = dict(jobs=n, queued=sum(w > 0 for w in wait), p95_queue_s=wait[k], max_queue_s=wait[-1],
                    changes=ledger_totals["changes"], makespan_s=ledger_totals["rounds"]*PERIOD,
                    charge_s=ledger_totals["charge_s"])
    for field, value in expected.items():
        check_value(metrics[field], value, field)
    require(metrics["gpu_rounds_by_lookup"] == ledger_totals["gpu_rounds_by_lookup"],
            "Wrong execution evidence totals")
    require(valid_number(metrics["schedule_total_wall_s"]) and metrics["schedule_total_wall_s"] >= 0,
            "Invalid schedule duration")
    check_value(metrics["schedule_mean_wall_s"], metrics["schedule_total_wall_s"]/ledger_totals["rounds"],
                "mean scheduler call time")


def check_run(manifest, cell, ref, freeze):
    wanted = dict(cell._asdict(), origin=ref.origin, freeze_sha256=freeze)
    for key in ("trace_sha256", "topology_sha256", "labels_sha256", "rounds", "ram", "supply"):
        wanted[key] = ref.manifest[key]
    for key, val in wanted.items():
        require(manifest.get(key) == val, f"Invalid run condition {key}")


def validate(item, cache, freeze, rates, catalog, fresh):
    cell, path, ref, nodes = item
    files = {k: digest(path/k) for k in PINNED[:4]}
    pins = dict(run=path.name, **cell._asdict(), files=files, freeze_sha256=freeze,
                auditor_sha256=code("task3_8_audit"), baseline=ref.name)
    dest = cache / (path.name + ".json")
    run = read_json(path/"run.json")
    check_run(run, cell, ref, freeze)
    jobs = same_inputs(read_json(path/"jobs.json"), ref.jobs)
    if not fresh and dest.is_file():
        old = read_json(dest)
        if all(old.get(k) == v for k, v in pins.items()):
            return old
    with gzip.open(path/"rounds.jsonl.gz", "rb") as f:
        totals = ledger(map(loads, f), jobs, ref.origin, nodes, rates, catalog, cell.cpu, cell.policy)
    metrics = read_json(path/"metrics.json")
    check_metrics(metrics, jobs, totals)
    require(run["planner_stats"]["solves"] == totals["solves"], "Unexpected optimization call count")
    require(valid_number(run["wall_seconds"]) and run["wall_seconds"] >= metrics["schedule_total_wall_s"],
            "Runtime smaller than scheduling time")
    result = dict(**pins, **totals)
    write_json(dest, result)
    print("Verified", path.name, totals["rounds"], "rounds", flush=True)
    return result


def planned(matrix, base, cache_only):
    keys = {(*group, seed, policy) for group in GROUPS for seed in SEEDS for policy in POLICIES}
    require(len(matrix.CELLS) == len(keys) and set(matrix.CELLS) == keys, "Incomplete or duplicate matrix")
    paths = {matrix.folder(base, c): c for c in matrix.CELLS}
    present = {p for p in (base/"runs").iterdir() if p.is_dir()}
    require(len(paths) == len(keys) and present <= paths.keys(), "Unexpected or ambiguous run directories")
    if cache_only:
        paths = {p: c for p, c in paths.items() if (p/"metrics.json").is_file()}
        require(paths, "No finished cell")
    else:
        require(present == paths.keys(), "Missing diagnostic replay")
    return paths


def audit(base, arena, workers=3, cache_only=False, fresh=False):
    require(workers > 0, "Workers must be positive")
    base, arena = base.resolve(), arena.resolve()
    plan = matrix.verify(base, arena)
    require(plan["primary"] == dict(mix=90, load=3, cpu=6, policy="joint", control="share", strict_goal_pct=20)
            and plan["cells"] == len(matrix.CELLS), "Unexpected primary comparison or matrix size")
    freeze = digest(base/"freeze.json")
    paths = planned(matrix, base, cache_only)
    records, sources, rates = baseline_sources(matrix.SOURCES, arena, plan)
    references, files = {}, {}
    for mix, load, cpu in GROUPS:
        for seed in SEEDS:
            group = mix, load, cpu, seed
            for policy in ("share", "preview"):
                cell = archive.Cell(mix, load, cpu, False, seed, policy)
                run, hashes = baseline_run(matrix.SOURCES, cell, records, sources[mix, load, seed], rates)
                files[run.name] = {k: hashes[k] for k in PINNED[:4]}
                check_pair(run, references.setdefault(group, run))
    require(files == plan["controls"], "Baseline identities or file hashes differ from frozen controls")
    checks = [(c, path, references[c[:-1]], sources[c.mix, c.load, c.seed][1]) for path, c in paths.items()]
    check = partial(validate, cache=base/"ledger_cache", freeze=freeze, rates=rates,
                    catalog=read_json(CATALOG), fresh=fresh)
    if workers == 1:
        rows = list(map(check, checks))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(checks))) as pool:
            rows = list(pool.map(check, checks))
    if cache_only:
        print("Checked", len(rows), "diagnostic runs. No aggregate published.")
        return
    for row in rows:
        require(row["run"] not in files, "Duplicate diagnostic replay")
        files[row["run"]] = row["files"]
    keys = ("jobs", "rounds", "solves", "active_job_rounds", "queued_job_rounds", "changes", "charge_s", "gpu_rounds",
            "work_iterations")
    columns = ("run", *matrix.Cell._fields, *keys)
    result = dict(runs=len(rows), baselines=2*len(references), groups=len(references), complete_matrix=True,
                  **{k: sum(r[k] for r in rows) for k in keys}, freeze_sha256=freeze,
                  auditor_sha256=code("task3_8_audit"), archive_audit_sha256=digest(matrix.SOURCES/"audit.json"),
                  archive_freeze_sha256=digest(matrix.SOURCES/"freeze.json"), files=files,
                  budget_violations=0, rate_mismatches=0, details=rows,
                  scope="Counts cover new runs only. Prior runs are tied to their audit, inputs and raw file hashes. "
                        "The verifier recomputes realized GPU layouts and rates, CPU and cache budgets and limits, "
                        "changes, costs, work, queueing, clocks and completion. It does not regenerate decisions "
                        "or show that a schedule is optimal.")
    write_csv(base/"audit.csv", [{k: r[k] for k in columns} for r in rows])
    write_json(base/"audit.json", result)
    print("Checked", len(rows), "diagnostic runs,", result["baselines"], "controls,", result["jobs"], "jobs")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    parser.add_argument("--arena", type=Path, default=archive.ARENA)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cache-only", action="store_true", help="Check finished cells without publishing totals")
    parser.add_argument("--fresh", action="store_true", help="Ignore matching cached ledgers")
    audit(**vars(parser.parse_args()))
