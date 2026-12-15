"""Task 4.1 same-source stress diagnostic, never additional independent windows.

Pair the standard 30% source inputs without redrawing labels or model requests.
Replace the two compressed clocks by one uniformly spaced submission schedule.
Each complete 320-job stream runs in a new instrumented Arena-Share process.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction
from functools import partial
from math import ceil
import os
from pathlib import Path
import subprocess
import sys

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
import task3_7_audit as audit37
from task3_7_matrix import (ARENA, CAPACITY, Cell, CLOCK, SOURCE, SPEC, TRACE, as_csv,
                           encoded, fingerprint, folder, inputs)
from task3_8_holdout import validate
from task3_9_holdout import SLOTS
from task3_9_slots import verify_slots
from task4_0_stream import arrivals, uniform


BASE = ROOT / "results/task4_1/stream/holdout"
SEEDS = tuple(range(4301, 4305))
PAIRS = {s: (4201+2*i, 4202+2*i) for i, s in enumerate(SEEDS)}
JOBS, OFFSET, END = 320, 0, 1280
MIXES, POLICIES = (30,), ("share",)
CELLS = tuple(Cell(30, 3, 6, False, seed, "share") for seed in SEEDS)
ROUND_MS = CAPACITY * 300000
source = inputs


def selected(formal_ids, templates, clock):
    """Identify actual prior inputs, without excluding every ID occurring in dummy_trace."""
    small = (1, 2, 4)
    used = [r["job_id"] for r in templates
            if int(r["num_gpu"]) in small and r["job_id"] not in formal_ids][:2048]
    early = [r["job_id"] for r in clock
             if int(r["submission_time"]) < 1945572 and int(r["num_gpu"]) in small][:7168]
    excluded = formal_ids.union(used, early)
    require(len(used) == 2048 and len(early) == 7168 and len(excluded) == len(formal_ids)+9216,
            "Incorrect or overlapping prior IDs")
    eligible = [(i, r) for i, r in enumerate(clock) if int(r["submission_time"]) >= 1945572
                and int(r["num_gpu"]) in small and r["job_id"] not in excluded]
    ids = {r["job_id"] for _, r in eligible}
    require(len(eligible) == len(ids) == 1825, "Unexpected or duplicated eligible population")
    indices, rows = zip(*eligible[:1280])
    times = [int(r["submission_time"]) for r in rows]
    require(times == sorted(times) and all(int(r["duration"]) > 0 for r in rows),
            "Reordered source or nonpositive work")
    selected_ids = {r["job_id"] for r in rows}
    overlap = [r for r in templates if r["job_id"] in selected_ids]
    require(len(overlap) == len(selected_ids) and {r["job_id"] for r in overlap} == selected_ids
            and all(int(r["num_gpu"]) in (8,16) for r in overlap), "Unexpected unused-template overlap")
    return list(rows), list(indices), dict(official_ids=len(formal_ids), prior_dummy=len(used),
           prior_early=len(early), eligible=len(ids), selected=len(rows), cutoff_inclusive=1945572,
           unused_dummy_overlap=len(overlap), unused_dummy_cards=dict(Counter(str(r["num_gpu"]) for r in overlap)),
           used_dummy_overlap=len(selected_ids.intersection(used)), data_row_indices_zero_based=True)


def raw_source(arena):
    def raw(name):
        return audit37.primary.source_rows(arena/"traces"/name)
    formal = {r["job_id"] for name in audit37.primary.TRACES.values() for r in raw(name)}
    return selected(formal, raw(SOURCE), raw(CLOCK))


def build(base, arena, create=False):
    import task4_1_holdout as standard
    frozen = standard.verify(standard.BASE, arena)
    require(frozen["source_begin"] == OFFSET and frozen["source_end_exclusive"] == END
            and frozen["seeds"] == [s for pair in PAIRS.values() for s in pair]
            and frozen["capacity"] == CAPACITY, "Different standard sample")
    raw, indices, provenance = raw_source(arena)
    history = frozen["source_audit"]
    require(history["selected_sha256"] == fingerprint(as_csv(raw))
            and history["excluded_overlap"] == 0 and history["eligible_jobs"] == provenance["eligible"]
            and history["selected_unused_dummy_overlap"] == provenance["unused_dummy_overlap"],
            "Independent source filter disagrees with standard holdout")
    old = read_json(ROOT/"results/task4_0/stream/holdout/freeze.json")
    require(old["holdout_sha256"] == audit37.code("task4_0_stream"), "Stream timing implementation drift")
    index = {}
    for i, cell in enumerate(CELLS):
        rows, labels, parts = [], {}, []
        specs = []
        for source_seed in PAIRS[cell.seed]:
            src = inputs(standard.BASE, cell._replace(seed=source_seed))
            part = frozen["inputs"][src.name]
            block = audit37.primary.source_rows(src/TRACE)
            tags = read_json(src/"labels.json")
            require(len(block) == len(tags) == JOBS//2 and not labels.keys() & tags.keys()
                    and {r["job_id"] for r in block} == tags.keys(), "Invalid source pair")
            rows.extend(block)
            labels.update(tags)
            parts.append(part)
            specs.append((src/SPEC).read_bytes())
        require(specs[0] == specs[1], "Mismatched GPUs")
        block = raw[i*JOBS:(i+1)*JOBS]
        require([r["job_id"] for r in rows] == [r["job_id"] for r in block],
                "Standard order disagrees with independently filtered source")
        cost = sum(x["cost_gpu_ms"] for x in parts)
        jobs, rounds = uniform(rows, cost)
        blobs = {TRACE: as_csv(jobs), SPEC: specs[0], "labels.json": encoded(labels)}
        dest = inputs(base, cell)
        info = dict(scenario=cell.scenario, mix=30, load=3, seed=cell.seed, jobs=len(jobs), rounds=rounds,
                    cost_gpu_ms=cost, realized_load=cost/(ROUND_MS*rounds),
                    reference_fallback=sum(x["reference_fallback"] for x in parts),
                    source_begin=OFFSET+i*JOBS, source_end_exclusive=OFFSET+(i+1)*JOBS,
                    raw_sha256=fingerprint(as_csv(block)), source_indices=indices[i*JOBS:(i+1)*JOBS],
                    source_seeds=list(PAIRS[cell.seed]), source_trace_sha256=[x["trace_sha256"] for x in parts],
                    source_labels_sha256=[x["labels_sha256"] for x in parts],
                    source_raw_sha256=[x["raw_sha256"] for x in parts],
                    tick_first=parts[0]["tick_first"], tick_last=parts[1]["tick_last"],
                    arrival_counts=arrivals(jobs, rounds), trace_sha256=fingerprint(blobs[TRACE]),
                    topology_sha256=fingerprint(blobs[SPEC]), labels_sha256=fingerprint(blobs["labels.json"]),
                    cards=dict(Counter(r["num_gpu"] for r in jobs)), models=dict(Counter(r["model_name"] for r in jobs)),
                    templates=dict(Counter(labels.values())))
        index[dest.name] = info
        blobs["meta.json"] = encoded(info)
        if create:
            dest.mkdir(parents=True, exist_ok=False)
            for name, value in blobs.items():
                (dest/name).write_bytes(value)
        require(set(blobs) == {p.name for p in dest.iterdir()} and
                all((dest/k).read_bytes() == v for k,v in blobs.items()), "Stream input changed")
    require(index.keys() == {p.name for p in (base/"inputs").iterdir()}, "Wrong input directories")
    inherited = {k: frozen[k] for k in ("versions", "oracle", "task37_sha256", "matrix37_sha256",
                                        "source_sha256", "inherited_matrix_sha256", "trace39_sha256", "slots39_sha256")}
    return dict(**inherited, seeds=list(SEEDS), cells=len(CELLS), policies=list(POLICIES), mixes=list(MIXES),
                settings=[[3, 6, False]], capacity=CAPACITY, source_begin=OFFSET, source_end_exclusive=END,
                previous_freeze_sha256=digest(standard.BASE/"freeze.json"), standard_sha256=frozen["holdout_sha256"],
                holdout_sha256=digest(Path(__file__)), independent_sample=False, jobs_per_window=JOBS,
                provenance=provenance, source_audit=history, stream40_sha256=audit37.code("task4_0_stream"),
                scope="Same-source arrival sensitivity only. Continuous paired windows, no midpoint reset.",
                inputs=index)


def check_inputs(base, arena, meta, freeze, rates, plan):
    """Reconstruct from official rows, independent permutations, exact work and fractional clocks."""
    sample, indices, provenance = raw_source(arena)
    require(plan["provenance"] == provenance, "Source mismatch")
    result = {}
    for i, cell in enumerate(CELLS):
        path = inputs(base, cell)
        info = plan["inputs"][path.name]
        nodes = audit37.check_topology(arena/"resources"/SPEC, path/SPEC)
        block = sample[i*320:(i+1)*320]
        require(info["source_indices"] == indices[i*320:(i+1)*320]
                and info["raw_sha256"] == fingerprint(as_csv(block)), "Wrong source fingerprints")
        rows, labels, cost, fallback = [], {}, 0, 0
        for k in (0, 1):
            original = block[160*k:160*(k+1)]
            derived, tags, _ = audit37.derive(original, 4201+2*i+k, 30, 3, nodes, rates)
            require(fingerprint(as_csv(original)) == info["source_raw_sha256"][k] and
                    fingerprint(as_csv(derived)) == info["source_trace_sha256"][k] and
                    fingerprint(encoded(tags)) == info["source_labels_sha256"][k], "Origin hash mismatch")
            rows.extend(derived)
            labels.update(tags)
        for row in rows:
            width, gpu, batch = int(row["num_gpu"]), row["gpu_type"], int(row["batch_size"])
            ms = audit37.reference_ms(rates, dict(nodes.values()), row["model_name"], batch, gpu, width)
            cost += ms * width * (int(row["num_iteration"])//5)
            local = min(width, dict(nodes.values())[gpu])
            n = width//local
            fallback += int(not rates[audit37.primary.model(row)][f"{n}_{gpu}_{n}_n_{local}_d"][1])
        rounds = ceil(Fraction(cost, 128*300000*3))
        origin = int(block[0]["submission_time"])
        for j, (r, src) in enumerate(zip(rows, block, strict=True)):
            t = origin + ceil(Fraction(300*j*rounds, 319))
            r.update(submission_time=str(t), deadline=str(Decimal(src["deadline"]) - int(src["submission_time"]) + t))
        require(rows == audit37.primary.source_rows(path/TRACE) and labels == read_json(path/"labels.json"),
                "Changed work, ordering, clock, deadline or label")
        _, assigned = audit37.primary.window(rows, 0, rounds)
        bins = Counter(t for t, _ in assigned.values())
        require(len(bins) == rounds and [bins[t] for t in range(rounds)] == info["arrival_counts"] and
                info["cost_gpu_ms"] == cost and info["rounds"] == rounds and info["reference_fallback"] == fallback
                and info["realized_load"] == cost/(128*300000*rounds) and info["cards"] == {"1":96,"2":128,"4":96},
                "Invalid round count, load or mix")
        expected = dict(trace_sha256=digest(path/TRACE), topology_sha256=digest(path/SPEC),
                        labels_sha256=digest(path/"labels.json"), rounds=rounds, freeze_sha256=freeze,
                        original_trace_sha256=meta["trace_hashes"]["philly"],
                        original_topology_sha256=meta["topology_sha256"])
        result[30, 3, cell.seed] = rows, nodes, labels, expected
    return result


def verify(base=BASE, arena=ARENA):
    plan = read_json(base/"freeze.json")
    require(plan == build(base, arena), "Stream inputs, source or policy drift")
    return plan


def prepare(base=BASE, arena=ARENA):
    require(not any((base/k).exists() for k in ("inputs", "runs", "freeze.json")), "Use a fresh base")
    base.mkdir(parents=True, exist_ok=True)
    if not (base/".gitignore").exists():
        (base/".gitignore").write_bytes(b"/inputs/\n/runs/\n/ledger_cache/\n")
    plan = build(base, arena, True)
    meta, rates = audit37.primary.load_rates(arena, audit37.primary.ORACLE)
    check_inputs(base, arena, meta, None, rates, plan)
    write_json(base/"freeze.json", plan)
    return verify(base, arena)


def replay_one(base, arena, index, sha):
    import task3_7_run
    import task3_9_trace
    plan = read_json(base/"freeze.json")
    require(index in range(len(CELLS)) and sha == digest(base/"freeze.json")
            and plan["trace39_sha256"] == audit37.code("task3_9_trace")
            and plan["holdout_sha256"] == digest(Path(__file__)), "Changed controller or unknown stream")
    cell = CELLS[index]
    with task3_9_trace.capture(folder(base, cell)):
        task3_7_run.replay(base, arena, cell, sha)


def run(base=BASE, arena=ARENA, workers=3, resume=False):
    verify(base, arena)
    sha = digest(base/"freeze.json")
    pending = []
    for i, cell in enumerate(CELLS):
        out = folder(base, cell)
        if out.exists():
            require(resume and (out/"schedule.json").is_file() and (out/SLOTS).is_file()
                    and read_json(out/"run.json")["freeze_sha256"] == sha, "Incomplete or existing run")
        else:
            pending.append(i)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")

    def launch_one(i):
        args = [sys.executable, "-B", str(Path(__file__).resolve()), "one", "--base", str(base),
                "--arena", str(arena), "--index", str(i), "--sha", sha]
        subprocess.run(args, stdout=subprocess.DEVNULL, env=env, check=True)
        print("Completed", folder(base, CELLS[i]).name, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(launch_one, pending))
    verify(base, arena)


launch = run


def audit(base=BASE, arena=ARENA, workers=3, fresh=False):
    plan = verify(base, arena)
    sha = digest(base/"freeze.json")
    meta, rates = audit37.primary.load_rates(arena, audit37.primary.ORACLE)
    sources = check_inputs(base, arena, meta, sha, rates, plan)
    paths = {folder(base, c): c for c in CELLS}
    require(set(paths) == {p for p in (base/"runs").iterdir() if p.is_dir()}
            and len(paths) == len(sources) == 4, "Expected exactly four streams")
    items = []
    for path, cell in paths.items():
        raw, nodes, labels, expected = sources[cell.mix, cell.load, cell.seed]
        replay = audit37.load_run(path)
        audit37.check_manifest(replay, cell, expected)
        audit37.check_jobs(replay, raw, nodes, labels, rates)
        items.append((path, replay, nodes, False))
    auditors = {name: audit37.code(name) for name in (*audit37.AUDIT_MODULES, "task3_8_holdout",
                "task3_9_trace", "task3_9_slots", "task4_0_stream", "task4_1_holdout", "task4_1_stream")}
    check = partial(validate, cache=base/"ledger_cache", rates=rates, fresh=fresh,
                    oracle_hash=meta["gpu_rates_sha256"], auditors=auditors)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(check, items))
    for row, (path, replay, nodes, _) in zip(rows, items, strict=True):
        slots = verify_slots(path, nodes)
        require(row["run"] == path.name and slots["slot_startups"] == row["jobs"] == JOBS
                and slots["slot_job_rounds"] == row["observed_job_rounds"]
                and slots["slot_gpu_rounds"] == row["observed_gpu_rounds"]
                and slots["slot_decisions"]+slots["slot_quiet_rounds"] == row["rounds"], "Inconsistent slots")
        row["artifact_sha256"][SLOTS] = digest(path/SLOTS)
        row["slots"] = slots
        row["input"] = plan["inputs"][inputs(base, paths[path]).name]
    result = {k: sum(r[k] for r in rows) for k in audit37.TOTALS}
    result.update(cells=len(rows), groups=len(sources), complete_matrix=True, complete_groups=True,
                  capped_cells=0, capped_violations=0, cluster_gpus=CAPACITY, runs=rows, freeze_sha256=sha,
                  verified_slot_controls=len(rows), independent_sample=False, jobs_per_window=JOBS,
                  gpu_rates_sha256=meta["gpu_rates_sha256"], auditor_sha256=auditors["task4_1_stream"],
                  slot_auditor_sha256=auditors["task3_9_slots"], standard_freeze_sha256=plan["previous_freeze_sha256"])
    write_json(base/"audit.json", result)
    print("Verified four continuous streams and their slot ledgers")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "audit", "one"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sha", help=argparse.SUPPRESS)
    a = parser.parse_args()
    base, arena = a.base.resolve(), a.arena.resolve()
    if a.action == "one":
        replay_one(base, arena, a.index, a.sha)
    elif a.action == "run":
        run(base, arena, a.workers, a.resume)
    elif a.action == "audit":
        audit(base, arena, a.workers, a.fresh)
    else:
        result = (prepare if a.action == "prepare" else verify)(base, arena)
        print(len(result["inputs"]), "same-source streams", digest(base/"freeze.json"))


if __name__ == "__main__":
    main()
