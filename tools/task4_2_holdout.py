"""Generate disjoint Task 4.2 arrivals and audit the uncapped Arena-Share controls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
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
import task4_1_holdout as previous
from task4_1_holdout import archive_checks, ids
from task3_9_holdout import SLOTS, slot_digest
from task3_9_slots import verify_slots

BASE = ROOT / "results/task4_2/holdout"
SEEDS = tuple(range(4401, 4404))
OFFSET, END = 1280, 1760
PREVIOUS_END = 7168
MIXES = (90, 30)
POLICIES = ("share",)
CELLS = tuple(Cell(m, 3, 6, False, seed, "share") for seed in SEEDS for m in MIXES)

def select(raw, official, dummy, templates, ticks):
    """Keep the next consecutive rows without duration trimming or replacement."""
    earlier, early, info = previous.select(raw, official, dummy, templates, ticks)
    excluded = official | ids(early) | ids(templates)
    candidates = [r for r in raw if r["num_gpu"] in ("1", "2", "4")
                  and int(r["submission_time"]) >= matrix36.CUTOFF and r["job_id"] not in excluded]
    require(earlier == candidates[:OFFSET] and len(candidates) == len(ids(candidates)) == 1825,
            "Eligibility or Task 4.1 prefix changed")
    chosen = candidates[OFFSET:END]
    keys = ids(chosen)
    require(len(keys) == END-OFFSET == JOBS*len(SEEDS) and keys.isdisjoint(excluded | ids(earlier)),
            "Repeated or missing job in new holdout")
    times = [int(r["submission_time"]) for r in chosen]
    require(times == sorted(times) and all(int(r["duration"]) > 0 for r in chosen) and
            all(times[i] < times[i+JOBS-1] for i in range(0, len(times), JOBS)), "Invalid clock or work")
    info.update(previous_late_excluded=len(earlier), previous_late_overlap=len(keys & ids(earlier)),
                previous_late_sha256=info["selected_sha256"], selected_jobs=len(keys),
                selected_unused_dummy_overlap=len((dummy-excluded) & keys), unused_after_selection=len(candidates)-END,
                selected_sha256=matrix36.fingerprint(matrix36.as_csv(chosen)),
                rule="Consecutive zero-based [1280,1760) of the 1825 Task 4.1 candidates, in file order. "
                     "No duration filter. Only actually executed dummy IDs are excluded. Both mixes reuse the same jobs.")
    return chosen, early, info


def late_archive(base, selected, prefix_sha):
    """Confirm 4.1 standard and stream archives both used the earlier 1280 IDs."""
    plan, report = read_json(base/"freeze.json"), read_json(base/"audit.json")
    freeze = digest(base/"freeze.json")
    require(report["complete_matrix"] and report["freeze_sha256"] == freeze and
            len(report["runs"]) == plan["cells"] and plan["source_end_exclusive"] == OFFSET and
            {r["trace_sha256"] for r in report["runs"]} == {x["trace_sha256"] for x in plan["inputs"].values()},
            "Stale Task 4.1 control archive")
    prefix = [None]*OFFSET
    for name, info in plan["inputs"].items():
        path = base/"inputs"/name/TRACE
        i, j = info["source_begin"], info["source_end_exclusive"]
        require(digest(path) == info["trace_sha256"] and 0 <= i < j <= OFFSET and j-i == info["jobs"],
                "Changed Task 4.1 input")
        keys = [r["job_id"] for r in audit37.primary.source_rows(path)]
        require(len(keys) == j-i and (not any(prefix[i:j]) or prefix[i:j] == keys), "Unpaired archived windows")
        prefix[i:j] = keys
    old = set(prefix)
    require(None not in old and len(old) == OFFSET and selected.isdisjoint(old)
            and matrix36.fingerprint(matrix36.as_csv([dict(job_id=k) for k in prefix])) == prefix_sha,
            "Task 4.1 executed identities differ from the excluded prefix")
    return dict(freeze_sha256=freeze, audit_sha256=digest(base/"audit.json"), distinct_executed=len(old),
                selected_overlap=len(old & selected))


def samples(arena):
    def rows(name):
        return audit37.primary.source_rows(arena/"traces"/name)
    official = {r["job_id"] for name in audit37.primary.TRACES.values() for r in rows(name)}
    templates, ticks = matrix36.pool(arena)
    raw, dummy = rows(CLOCK), rows(SOURCE)
    chosen, early, info = select(raw, official, ids(dummy), templates, ticks)
    selected = ids(chosen)
    info["archives"] = archive_checks(early, templates, selected)
    excluded = official | ids(early) | ids(templates)
    prefix = [dict(job_id=r["job_id"]) for r in raw if r["num_gpu"] in ("1", "2", "4")
              and int(r["submission_time"]) >= matrix36.CUTOFF and r["job_id"] not in excluded][:OFFSET]
    prefix_sha = matrix36.fingerprint(matrix36.as_csv(prefix))
    for name in ("task4_1/holdout", "task4_1/stream/holdout"):
        info["archives"][name] = late_archive(ROOT/"results"/name, selected, prefix_sha)
    info["official_sha256"] = {f: digest(arena/"traces"/f) for f in audit37.primary.TRACES.values()}
    info["unused_dummy_cards"] = dict(Counter(r["num_gpu"] for r in dummy if r["job_id"] in selected))
    return [(seed, chosen[i*JOBS:(i+1)*JOBS]) for i, seed in enumerate(SEEDS)], info


def windows(arena):
    yield from samples(arena)[0]


def build(base, arena, create=False):
    saved = previous.BASE/"freeze.json"
    archived = read_json(saved)
    require(archived["source_end_exclusive"] == OFFSET and archived["holdout_sha256"] ==
            code("task4_1_holdout") and archived["trace39_sha256"] == code("task3_9_trace")
            and archived["slots39_sha256"] == code("task3_9_slots"), "Task 4.1 source or recorder drift")
    blocks, history = samples(arena)
    require(history["previous_late_sha256"] == archived["source_audit"]["selected_sha256"], "Old prefix drift")
    with patch.multiple(generator, SEEDS=SEEDS, OFFSET=OFFSET, END=END, MIXES=MIXES, POLICIES=POLICIES,
                        CELLS=CELLS, windows=lambda _: iter(blocks)):
        plan = generator.build(base, arena, create)
    require(archived["holdout38_sha256"] == plan["holdout_sha256"], "Changed workload generator")
    for key in ("previous_freeze_sha256", "oracle", "versions", "source_sha256", "task37_sha256",
                "matrix37_sha256", "inherited_matrix_sha256", "mixes", "settings", "capacity", "policies"):
        require(plan[key] == archived[key], f"Changed source or policy: {key}")
    for key in ("holdout40_freeze_sha256", "holdout40_sha256", "holdout39_freeze_sha256", "holdout39_sha256", "holdout38_freeze_sha256",
                "holdout38_sha256", "trace39_sha256", "slots39_sha256"):
        plan[key] = archived[key]
    plan.update(holdout41_freeze_sha256=digest(saved), holdout41_sha256=archived["holdout_sha256"],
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


def launch(base=BASE, arena=ARENA, workers=3, resume=False):
    require(1 <= workers <= 3, "Use one to three workers")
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


run = launch


def confirm_slots(base, result):
    paths = {folder(base, c).name: c for c in CELLS}
    require(len(result["runs"]) == len(paths) == len(CELLS) and set(paths) == {r["run"] for r in result["runs"]},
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


def audit(base=BASE, arena=ARENA, workers=3, fresh=False):
    require(1 <= workers <= 3, "Use one to three workers")
    plan = verify(base, arena)
    sha = digest(base/"freeze.json")
    meta, rates = audit37.primary.load_rates(arena, audit37.primary.ORACLE)
    sources = check_inputs(base, arena, meta, sha, rates, plan)
    items = []
    paths = {folder(base, c): c for c in CELLS}
    require(len(paths) == len(CELLS) == len(sources) == 6 and
            set(paths) == {p for p in (base/"runs").iterdir() if p.is_dir()}, "Missing or extra controls")
    for path, cell in paths.items():
        raw, nodes, labels, expected = sources[cell.mix, cell.load, cell.seed]
        run = audit37.load_run(path)
        audit37.check_manifest(run, cell, expected)
        audit37.check_jobs(run, raw, nodes, labels, rates)
        items.append((path, run, nodes, False))
    auditors = {name: audit37.code(name) for name in (*audit37.AUDIT_MODULES, "task3_8_holdout",
                                                        "task3_9_holdout", "task3_9_trace", "task3_9_slots",
                                                       "task4_1_holdout", "task4_2_holdout")}
    check = partial(generator.validate, cache=base/"ledger_cache", rates=rates, fresh=fresh,
                    oracle_hash=meta["gpu_rates_sha256"], auditors=auditors)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(check, items))
    require({r["run"] for r in rows} == {p.name for p in paths}, "Missing ledger")
    for row in rows:
        row["artifact_sha256"][SLOTS] = slot_digest(base/"runs"/row["run"]/SLOTS)
    result = {k: sum(r[k] for r in rows) for k in audit37.TOTALS}
    result.update(cells=len(rows), groups=len(sources), complete_matrix=True, complete_groups=True,
                  capped_cells=0, capped_violations=0, cluster_gpus=CAPACITY, runs=rows, freeze_sha256=sha,
                  gpu_rates_sha256=meta["gpu_rates_sha256"], auditor_sha256=auditors["task3_9_holdout"])
    confirm_slots(base, result)
    write_json(base/"audit.json", result)
    print("Verified", len(rows), "Share ledgers")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "audit", "one"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--workers", type=int, choices=range(1, 4), default=3)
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
