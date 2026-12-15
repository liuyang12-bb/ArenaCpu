"""Generate disjoint Task 4.1 arrivals and audit the uncapped Arena-Share controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_2_validate import code
import task3_6_matrix as matrix36
import task3_7_audit as audit37
from task3_7_matrix import ARENA, CAPACITY, Cell, CLOCK, JOBS, SOURCE, SPEC, TRACE, folder, inputs
import task3_8_holdout as generator
import task3_9_holdout as prior
import task4_0_holdout as previous
from task3_9_holdout import SLOTS, slot_digest
from task3_9_slots import verify_slots

BASE = ROOT / "results/task4_1/holdout"
SEEDS = tuple(range(4201, 4209))
OFFSET, END = 0, 1280
PREVIOUS_END = 7168
MIXES = (90, 30)
POLICIES = ("share",)
CELLS = tuple(Cell(m, 3, 6, False, seed, "share") for seed in SEEDS for m in MIXES)
ARCHIVES = (("task3_6", 0, 2048), ("task3_7", 2048, 3328), ("task3_8/holdout", 3328, 4608),
            ("task3_9/holdout", 4608, 5888), ("task4_0/holdout", 5888, PREVIOUS_END))


def ids(rows):
    return {r["job_id"] for r in rows}


def archive_checks(early, templates, selected):
    """Match every archived trace with the raw IDs and original source digests used at execution."""
    pins = {}
    for name, start, end in ARCHIVES:
        base = ROOT/"results"/name
        frozen = read_json(base/"freeze.json")
        report = read_json(base/"audit.json")
        freeze = digest(base/"freeze.json")
        require(report["complete_matrix"] and report["freeze_sha256"] == freeze and
                len(report["runs"]) == frozen["cells"] and
                {r["trace_sha256"] for r in report["runs"]} ==
                {r["trace_sha256"] for r in frozen["inputs"].values()}, "Stale archived audit: "+name)
        seen = set()
        source = templates if start == 0 else early
        for key, meta in frozen["inputs"].items():
            begin, stop = meta["source_begin"], meta["source_end_exclusive"]
            path = base/"inputs"/key/TRACE
            raw = source[begin:stop]
            require(start <= begin < stop <= end and len(raw) == meta["jobs"] and
                    digest(path) == meta["trace_sha256"], "Changed archive: "+name)
            records = audit37.primary.source_rows(path)
            require([r["job_id"] for r in raw] == [r["job_id"] for r in records],
                    "Archive ID order mismatch: "+name)
            field = "original_jobs_sha256" if start == 0 else "raw_sha256"
            require(matrix36.fingerprint(matrix36.as_csv(raw)) == meta[field], "Raw source drift: "+name)
            if start == 0:
                require(matrix36.fingerprint(matrix36.as_csv(early[begin:stop])) == meta["tick_ids_sha256"],
                        "Task 3.6 clock drift")
            seen.update(ids(records))
        require(seen == ids(source[start:end]) and len(seen) == end-start and seen.isdisjoint(selected),
                "Missing or repeated historical source: "+name)
        pins[name] = dict(freeze_sha256=freeze, audit_sha256=digest(base/"audit.json"),
                          distinct_executed=len(seen), selected_overlap=len(seen & selected))
    return pins


def select(raw, official, dummy, templates, ticks):
    """Select by file order and ID only. Never discard a long job or resample."""
    eligible = [r for r in raw if r["num_gpu"] in ("1", "2", "4")]
    early = [r for r in eligible if int(r["submission_time"]) < matrix36.CUTOFF][:PREVIOUS_END]
    require(len(early) == len(ids(early)) == PREVIOUS_END and len(templates) == len(ids(templates)) == 2048
            and ticks == early[:2048], "Incorrect exclusion history")
    used = ids(templates)
    excluded = official | used | ids(early)
    candidates = [r for r in eligible if int(r["submission_time"]) >= matrix36.CUTOFF
                  and r["job_id"] not in excluded]
    chosen = candidates[OFFSET:END]
    keys = ids(chosen)
    require(len(candidates) == len(ids(candidates)) == 1825 and len(keys) == JOBS*len(SEEDS) == END
            and keys.isdisjoint(excluded), "Unexpected source pool or reused IDs")
    times = [int(r["submission_time"]) for r in chosen]
    require(times == sorted(times) and all(int(r["duration"]) > 0 for r in chosen), "Invalid order or work")
    unused = dummy - excluded
    info = dict(clock=CLOCK, minimum_submission_time=matrix36.CUTOFF, requested_gpus=[1, 2, 4],
                old_clock_excluded=len(early), used_dummy_excluded=len(used), official_ids=len(official),
                eligible_jobs=len(candidates), selected_jobs=len(keys), excluded_overlap=len(keys & excluded),
                eligible_unused_dummy_overlap=len(unused & ids(candidates)),
                selected_unused_dummy_overlap=len(unused & keys),
                selected_sha256=matrix36.fingerprint(matrix36.as_csv(chosen)),
                rule="First 1280 eligible rows in file order. No duration filtering. IDs present only in "
                     "unexecuted dummy rows are retained. The two mixes reuse the same source jobs.")
    return chosen, early, info


def samples(arena):
    def rows(name):
        return audit37.primary.source_rows(arena/"traces"/name)
    official = {r["job_id"] for name in audit37.primary.TRACES.values() for r in rows(name)}
    templates, ticks = matrix36.pool(arena)
    chosen, early, info = select(rows(CLOCK), official, ids(rows(SOURCE)), templates, ticks)
    info["archives"] = archive_checks(early, templates, ids(chosen))
    info["official_sha256"] = {f: digest(arena/"traces"/f) for f in audit37.primary.TRACES.values()}
    return [(seed, chosen[i*JOBS:(i+1)*JOBS]) for i, seed in enumerate(SEEDS)], info


def windows(arena):
    yield from samples(arena)[0]


def build(base, arena, create=False):
    saved = previous.BASE/"freeze.json"
    archived = read_json(saved)
    require(archived["source_end_exclusive"] == PREVIOUS_END and archived["holdout_sha256"] ==
            code("task4_0_holdout") and archived["trace39_sha256"] == code("task3_9_trace")
            and archived["slots39_sha256"] == code("task3_9_slots"), "Task 4.0 source or recorder drift")
    blocks, history = samples(arena)
    with patch.multiple(generator, SEEDS=SEEDS, OFFSET=OFFSET, END=END, MIXES=MIXES, POLICIES=POLICIES,
                        CELLS=CELLS, windows=lambda _: iter(blocks)):
        plan = generator.build(base, arena, create)
    require(archived["holdout38_sha256"] == plan["holdout_sha256"], "Changed workload generator")
    for key in ("previous_freeze_sha256", "oracle", "versions", "source_sha256", "task37_sha256",
                "matrix37_sha256", "inherited_matrix_sha256", "mixes", "settings", "capacity", "policies"):
        require(plan[key] == archived[key], f"Changed source or policy: {key}")
    for key in ("holdout39_freeze_sha256", "holdout39_sha256", "holdout38_freeze_sha256",
                "holdout38_sha256", "trace39_sha256", "slots39_sha256"):
        plan[key] = archived[key]
    plan.update(holdout40_freeze_sha256=digest(saved), holdout40_sha256=archived["holdout_sha256"],
                holdout_sha256=digest(Path(__file__)), source_audit=history)
    return plan


def verify(base=BASE, arena=ARENA):
    plan = read_json(base/"freeze.json")
    require(plan == build(base, arena), "Changed control design, recorder, auditor or inputs")
    return plan


def prepare(base=BASE, arena=ARENA):
    require(not any((base/k).exists() for k in ("freeze.json", "inputs", "runs")), "Use a fresh base")
    write_json(base/"freeze.json", build(base, arena, True))
    return verify(base, arena)


def check_inputs(base, arena, meta, freeze, rates, plan):
    """Independently reconstruct rows, labels and reference work using rational arithmetic."""
    with patch.multiple(generator, windows=windows, MIXES=MIXES):
        return generator.check_inputs(base, arena, meta, freeze, rates, plan)


def replay_one(base, arena, index, sha):
    require(index in range(len(CELLS)) and digest(base/"freeze.json") == sha, "Unknown cell or freeze")
    plan = read_json(base/"freeze.json")
    require(digest(Path(__file__)) == plan["holdout_sha256"] and
            code("task3_9_trace") == plan["trace39_sha256"], "Worker or instrumentation drift")
    import task3_7_run
    import task3_9_trace
    cell = CELLS[index]
    with task3_9_trace.capture(folder(base, cell)):
        task3_7_run.replay(base, arena, cell, sha)


def launch(base, arena, workers, resume):
    verify(base, arena)
    sha = digest(base/"freeze.json")
    queue = []
    for i, cell in enumerate(CELLS):
        path = folder(base, cell)
        if path.exists():
            require(resume and (path/"schedule.json").is_file() and (path/SLOTS).is_file() and
                    read_json(path/"run.json")["freeze_sha256"] == sha, f"Partial or existing run: {path}")
        else:
            queue.append(i)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")

    def one(index):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "one", "--base", str(base),
               "--arena", str(arena), "--index", str(index), "--sha", sha]
        subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, check=True)
        print("Completed", folder(base, CELLS[index]).name, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, queue))
    verify(base, arena)


def confirm_slots(base, result):
    paths = {folder(base, c).name: c for c in CELLS}
    require(len(result["runs"]) == len(paths) == 16 and set(paths) == {r["run"] for r in result["runs"]},
            "Missing or duplicate Share control")
    for row in result["runs"]:
        cell = paths[row["run"]]
        path = folder(base, cell)
        stats = verify_slots(path, topology(inputs(base, cell)/SPEC))
        require(row["artifact_sha256"][SLOTS] == digest(path/SLOTS) and
                stats["slot_startups"] == row["jobs"] == JOBS and
                stats["slot_job_rounds"] == row["observed_job_rounds"] and
                stats["slot_gpu_rounds"] == row["observed_gpu_rounds"] and
                stats["slot_decisions"] + stats["slot_quiet_rounds"] == row["rounds"],
                f"Physical slot ledger mismatch: {path.name}")
        row["slots"] = stats
    result.update(ledger_auditor_sha256=result["auditor_sha256"], auditor_sha256=digest(Path(__file__)),
                  slot_auditor_sha256=code("task3_9_slots"), verified_slot_controls=len(paths))


def audit(base=BASE, arena=ARENA, workers=4, fresh=False):
    # Publish the inherited control audit only after checking every physical slot and debit.
    def publish(path, result):
        require(path == base/"audit.json", "Unexpected audit destination")
        confirm_slots(base, result)
        write_json(path, result)

    with patch.multiple(prior, CELLS=CELLS, verify=verify, check_inputs=check_inputs, write_json=publish):
        return prior.audit(base, arena, workers, fresh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "audit", "one"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sha", help=argparse.SUPPRESS)
    args = parser.parse_args()
    base, arena = args.base.resolve(), args.arena.resolve()
    if args.action == "one":
        replay_one(base, arena, args.index, args.sha)
    elif args.action == "run":
        launch(base, arena, args.workers, args.resume)
    elif args.action == "audit":
        audit(base, arena, args.workers, args.fresh)
    else:
        plan = (prepare if args.action == "prepare" else verify)(base, arena)
        print(len(plan["inputs"]), "inputs,", plan["cells"], "controls,", digest(base/"freeze.json"))


if __name__ == "__main__":
    main()
