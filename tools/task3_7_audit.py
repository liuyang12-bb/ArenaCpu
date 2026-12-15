"""Independently audit the Task 3.7 small-job inputs, paired replays and GPU ceilings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
from fractions import Fraction
from functools import partial
import gzip
from math import ceil, isclose
from pathlib import Path
from random import Random
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_2_audit import SPEC
from task3_2_validate import code
import task3_3_audit as primary
from task3_3_load import write_csv
from task3_4_audit import TOTALS, flat, loads
from task3_5_audit import NEW_PINS, PINS
import task3_6_audit as prior
import task3_7_matrix as matrix


AUDIT_MODULES = (*prior.AUDIT_MODULES, "task3_7_audit")
WIDTHS = ("expanded_jobs", "expanded_job_rounds", "expanded_gpu_rounds", "max_assigned_gpus")


MIXES = (30, 50, 70, 90)
POLICIES = ("share", "preview")
SETTINGS = ((3, 6, False), (6, 6, False), (3, 3, False), (3, 6, True))
SEEDS = tuple(range(3701, 3709))
CAPACITY, JOBS = 128, 160


def planned(base, cache_only):
    cells = matrix.CELLS
    expected = {(mix, load, cpu, capped, seed, policy)
                for mix in MIXES for load, cpu, capped in SETTINGS for seed in SEEDS for policy in POLICIES}
    require(len(cells) == len(expected) and expected == set(cells), "Missing or duplicate planned cells")
    paths = {matrix.folder(base, cell): cell for cell in cells}
    present = {p for p in (base / "runs").iterdir() if p.is_dir()}
    require(len(paths) == len(cells) and present <= paths.keys(), "Unplanned replay or path collision")
    if cache_only:
        paths = {p: c for p, c in paths.items() if (p / "schedule.json").is_file()
                 and (c.policy != "preview" or (p / "telemetry.json").is_file())
                 and "wall_seconds" in read_json(p / "run.json")}
        require(paths, "No complete replay available")
    else:
        require(present == paths.keys(), f"Missing replays: {sorted(p.name for p in paths.keys()-present)}")
    return paths


def check_topology(original, derived):
    source, = read_json(original)
    experiment, = read_json(derived)
    require(list(source) == list(experiment), "Changed GPU order")
    for gpu, spec in source.items():
        count, rem = divmod(spec["node_num"], 10)
        require(rem == 0 and type(experiment[gpu]["node_num"]) is int and
                experiment[gpu] == dict(spec, node_num=count), f"Invalid reduced topology for {gpu}")
    nodes = topology(derived)
    require(sum(k for _, k in nodes.values()) == CAPACITY, "Wrong cluster capacity")
    return nodes


def windows(arena):
    root = arena / "traces"
    historical = {r["job_id"] for name in primary.TRACES.values() for r in primary.source_rows(root / name)}
    historical.update(r["job_id"] for r in primary.source_rows(root / "dummy_trace.csv"))
    raw = [r for r in primary.source_rows(root / "simulate_trace_row.csv")
           if int(r["num_gpu"]) in (1, 2, 4) and int(r["submission_time"]) < 1945572]
    historical.update(r["job_id"] for r in raw[:2048])
    n = JOBS * len(SEEDS)
    selected = raw[2048:2048+n]
    keys = {r["job_id"] for r in selected}
    require(len(raw) == 7231 and len(keys) == n and not keys & historical, "Duplicate or reused source jobs")
    stamps = [int(r["submission_time"]) for r in selected]
    require(stamps == sorted(stamps) and stamps[0] >= int(raw[2047]["submission_time"]), "Unordered arrivals")
    for i, seed in enumerate(SEEDS):
        yield seed, selected[i*JOBS:(i+1)*JOBS]


MODELS = (("moe__690M", 256, "a100"), ("moe__690M", 256, "a40"), ("moe__690M", 256, "v100"),
          ("moe__690M", 256, "a10"), ("bert__760M", 128, "a100"), ("bert__760M", 128, "a40"),
          ("wide_resnet__500M", 256, "v100"), ("wide_resnet__500M", 256, "a40"))
FOUR = {30: 48, 50: 32, 70: 16, 90: 8}


def assignments(seed):
    """Regenerate the balanced permutation without importing the source generator."""
    rng = Random(seed)
    order = list(range(JOBS))
    rng.shuffle(order)
    mapping = {}
    for start in range(0, JOBS, 8):
        specs = list(MODELS)
        labels = ["low_sensitivity"] * 4 + ["cpu_sensitive"] * 2 + ["cpu_cache_sensitive"] * 2
        rng.shuffle(specs)
        rng.shuffle(labels)
        for k, choice in enumerate(zip(specs, labels, strict=True), start):
            mapping[order[k]] = (k, *choice)
    return [mapping[i] for i in range(JOBS)]


def reference_ms(rates, widths, model, batch, gpu, cards):
    width = min(widths[gpu], cards)
    nodes, rem = divmod(cards, width)
    layout = f"{nodes}_{gpu}_{nodes}_n_{width}_d"
    key = model.replace("__", "_") + "_" + str(batch)
    require(not rem and layout in rates.get(key, {}), "Missing request layout")
    speed, exact = rates[key][layout]
    require(cards != 1 or exact, "Single-card work cannot use a fallback")
    ms = batch / speed * 1000
    require(round(ms) > 0 and isclose(ms, round(ms), abs_tol=1e-8), "Invalid GPU oracle precision")
    return round(ms)


def derive(block, seed, mix, load, nodes, rates):
    widths = dict(nodes.values())
    result, labels, total = [], {}, 0
    times = [int(r["submission_time"]) for r in block]
    require(times == sorted(times) and times[-1] > times[0], "Invalid source clock")
    for row, (rank, spec, label) in zip(block, assignments(seed), strict=True):
        model, batch, gpu = spec
        cards = 1 if rank < JOBS * mix // 100 else 4 if rank >= JOBS - FOUR[mix] else 2
        one = reference_ms(rates, widths, model, batch, gpu, 1)
        work = int(Fraction(int(row["duration"]) * 1000, one) + Fraction(1, 2))
        require(work > 0, "Empty synthetic job")
        total += work * cards * reference_ms(rates, widths, model, batch, gpu, cards)
        labels[row["job_id"]] = label
        result.append(dict(job_id=row["job_id"], submission_time=None, num_iteration=str(work * 5),
                           model_name=model, deadline=None, batch_size=str(batch), num_gpu=str(cards), gpu_type=gpu))
    length = max(1, ceil(Fraction(total, CAPACITY * 300000 * load)))
    for r, original, t in zip(result, block, times, strict=True):
        stamp = times[0] + ceil(Fraction((t-times[0]) * length * 300, times[-1]-times[0]))
        r.update(submission_time=str(stamp), deadline=str(Decimal(original["deadline"]) + stamp - t))
    return result, labels, length


def check_inputs(base, arena, meta, freeze, rates, plan):
    sources = {}
    for seed, block in windows(arena):
        for mix in MIXES:
            for load in (3, 6):
                cell = matrix.Cell(mix, load, 6, False, seed, "share")
                directory = matrix.inputs(base, cell)
                trace, spec = directory / matrix.TRACE, directory / matrix.SPEC
                label_file = directory / "labels.json"
                nodes = check_topology(arena / SPEC, spec)
                raw, labels, length = derive(block, seed, mix, load, nodes, rates)
                with trace.open(encoding="utf-8-sig", newline="") as f:
                    reader = csv.reader(f, strict=True)
                    require(next(reader, None) == list(raw[0]), "Changed trace column order")
                    for i, (actual, expected) in enumerate(zip(reader, raw, strict=True), 1):
                        require(actual == list(expected.values()), f"{directory.name}: changed row {i}")
                require(read_json(label_file) == labels, f"{directory.name}: changed host labels")
                fields = dict(trace_sha256=digest(trace), topology_sha256=digest(spec),
                              labels_sha256=digest(label_file), rounds=length)
                info = read_json(directory / "meta.json")
                require(info == plan["inputs"][directory.name], "Changed input metadata")
                for k, v in dict(fields, mix=mix, load=load, seed=seed, jobs=JOBS).items():
                    require(info.get(k) == v, f"{directory.name}: incorrect metadata {k}")
                expected = dict(fields, freeze_sha256=freeze, original_trace_sha256=meta["trace_hashes"]["philly"],
                                original_topology_sha256=meta["topology_sha256"])
                sources[mix, load, seed] = raw, nodes, labels, expected
    require(len(sources) == len(plan["inputs"]), "Wrong derived input count")
    return sources


def check_jobs(run, raw, nodes, labels, rates):
    """Apply independently reconstructed labels to the legacy input audit only."""
    def assign(expected, percent, seed):
        require(percent == 50 and seed == run.manifest["seed"] and set(expected) == set(labels),
                "Invalid seed, template share, or job population")
        for uid, rec in expected.items():
            rec["template"] = labels[uid]

    require(len(run.jobs) == len(raw), "Dropped jobs")
    with patch.object(primary, "assign_classes", assign):
        primary.check_inputs(run, raw, nodes, rates)


def check_manifest(run, cell, expected):
    m = run.manifest
    wanted = dict(expected, **cell._asdict(), scenario=f"m{cell.mix}_l{cell.load}",
                  trace_type="philly", trace_filename=matrix.TRACE,
                  skip_rounds=0, window="custom", final_state_sha256=code("task3_3_small_checked"),
                  task33_sha256=code("task3_3_run"), task37_sha256=code("task3_7_run"),
                  matrix37_sha256=code("task3_7_matrix"))
    for field, value in wanted.items():
        require(m.get(field) == value and type(m[field]) is type(value), f"{run.name}: changed {field}")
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


def exposure(rows, jobs, capped):
    """Use the entire realized layout, including distributed placements and the drain phase."""
    expanded = set()
    rounds = cards = peak = active = allocated = 0
    for record in rows:
        for job in record["running"]:
            key = job["job"]
            requested = jobs[key]["requested_gpus"]
            count = sum(node[1] for node in job["nodes"])
            active += 1
            allocated += count
            peak = max(peak, count)
            if count > requested:
                require(not capped, f"Above request at round {record['round']} for {key}: {count} > {requested}")
                expanded.add(key)
                rounds += 1
                cards += count - requested
    return dict(expanded_jobs=len(expanded), expanded_job_rounds=rounds, expanded_gpu_rounds=cards,
                max_assigned_gpus=peak, observed_job_rounds=active, observed_gpu_rounds=allocated)


def validate(item, cache, rates, oracle_hash, auditors, fresh):
    path, run, nodes, capped = item
    files = prior.payload(path, run.manifest["policy"])
    pins = dict(artifact_sha256=files, auditors=auditors, gpu_rates_sha256=oracle_hash,
                auditor_sha256=auditors["task3_7_audit"], freeze_sha256=run.manifest["freeze_sha256"])
    dest = cache / (run.name + ".json")
    if not fresh and dest.is_file():
        old = read_json(dest)
        if old.get("run") == run.name and all(old.get(k) == v for k, v in pins.items()):
            print("Cached", run.name, flush=True)
            return old
    row = prior.verify_execution(path, run, nodes, rates)
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        widths = exposure(map(loads, stream), run.jobs, capped)
    require(widths["observed_job_rounds"] == row["active_job_rounds"] and
            widths["observed_gpu_rounds"] == row["scopes"]["all"]["gpu_rounds"], "Incomplete width audit")
    row.update(**pins, **widths, mix=run.manifest["mix"], load=run.manifest["load"], capped=capped,
               decisions=prior.check_decisions(path, run, nodes, rates, files))
    write_json(dest, row)
    print("Verified", run.name, row["rounds"], "rounds", flush=True)
    return row


def audit(base, arena, workers=1, oracle=primary.ORACLE, fresh=False, cache_only=False):
    require(workers > 0, "Use positive workers")
    base, arena = base.resolve(), arena.resolve()
    plan = matrix.verify(base, arena)
    require(plan["primary"] == dict(mix=90, load=3, cpu=6, capped=False, policy="preview",
                                    control="share", strict_goal_pct=20), "Unexpected primary comparison")
    freeze = digest(base / "freeze.json")
    meta, rates = primary.load_rates(arena, oracle)
    require(plan["oracle"] == meta, "GPU oracle differs from protocol")
    paths = planned(base, cache_only)
    sources = check_inputs(base, arena, meta, freeze, rates, plan)
    groups, inputs, items = {}, {}, []
    for path, cell in paths.items():
        run = load_run(path)
        raw, nodes, labels, expected = sources[cell.mix, cell.load, cell.seed]
        check_manifest(run, cell, expected)
        check_jobs(run, raw, nodes, labels, rates)
        # Also check the no-expansion sensitivity against the normal run at the same budget.
        key = cell.mix, cell.load, cell.cpu, cell.seed
        check_pair(run, inputs.setdefault(key, run))
        groups.setdefault(cell[:-1], []).append(cell.policy)
        items.append((path, run, nodes, cell.capped))
    auditors = {name: code(name) for name in AUDIT_MODULES}
    validate_cell = partial(validate, cache=base / "ledger_cache", rates=rates, fresh=fresh,
                            oracle_hash=meta["gpu_rates_sha256"], auditors=auditors)
    if workers == 1:
        rows = list(map(validate_cell, items))
    else:
        with ProcessPoolExecutor(max_workers=min(len(items), workers)) as pool:
            rows = list(pool.map(validate_cell, items))
    if cache_only:
        print("Checked", len(rows), "cells. No aggregate published.")
        return
    require({r["run"] for r in rows} == {p.name for p in paths} and
            all(sorted(p) == sorted(POLICIES) for p in groups.values()), "Incomplete paired group")
    coverage = [dict(zip(("mix", "load", "cpu", "capped", "seed"), k), present=list(POLICIES), missing=[])
                for k in sorted(groups)]
    report = {k: sum(r[k] for r in rows) for k in TOTALS}
    report.update(cells=len(rows), groups=len(groups), coverage=coverage, complete_groups=True,
                  complete_matrix=True, cluster_gpus=CAPACITY, runs=rows, freeze_sha256=freeze,
                  gpu_rates_sha256=meta["gpu_rates_sha256"], auditor_sha256=auditors["task3_7_audit"],
                  capped_cells=sum(r["capped"] for r in rows), capped_violations=0,
                  scope="Rebuilt the job mix, host labels, timing and work from the original arrival rows. "
                        "Verified all recorded budgets, effective rates, charges, waiting, retries, final states "
                        "and logged choices, including realized GPU counts throughout the drain. Extra GPU-rounds "
                        "count only allocated GPUs above the original request. The audit does not recreate the "
                        "candidate search, peer vectors on arrivals, release predictions or recovery credits.")
    write_csv(base / "audit.csv", [dict(mix=r["mix"], load=r["load"], capped=r["capped"], scenario=r["scenario"],
                                       cluster_gpus=r["cluster_gpus"], **{k: r[k] for k in WIDTHS}, **flat(r))
                                  for r in rows])
    write_json(base / "audit.json", report)
    print("Verified", report["cells"], "cells,", report["jobs"], "jobs,", report["rounds"], "rounds")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    parser.add_argument("--arena", type=Path, default=matrix.ARENA)
    parser.add_argument("--oracle", type=Path, default=primary.ORACLE)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fresh", action="store_true", help="Recheck all selected raw ledgers")
    parser.add_argument("--cache-only", action="store_true", help="Check finished cells without publishing totals")
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
