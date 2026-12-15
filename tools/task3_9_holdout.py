"""Freeze disjoint Task 3.9 windows and run only instrumented, uncapped Arena-Share."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import gzip
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
import task3_7_audit as audit37
from task3_7_matrix import ARENA, CAPACITY, Cell, CLOCK, JOBS, SOURCE, SPEC, TRACE, folder, inputs
import task3_8_holdout as prior

BASE = ROOT / "results/task3_9/holdout"
SEEDS = tuple(range(3901, 3909))
OFFSET, END = 4608, 5888
PREVIOUS_END = prior.END
MIXES = (90, 30)
POLICIES = ("share",)
CELLS = tuple(Cell(m, 3, 6, False, seed, "share") for seed in SEEDS for m in MIXES)
SLOTS = "slots.jsonl.gz"


def windows(arena):
    def rows(name):
        return audit37.primary.source_rows(arena/"traces"/name)

    seen = {r["job_id"] for name in (*audit37.primary.TRACES.values(), SOURCE) for r in rows(name)}
    early = [r for r in rows(CLOCK) if int(r["submission_time"]) < 1945572 and r["num_gpu"] in ("1", "2", "4")]
    seen.update(r["job_id"] for r in early[:OFFSET])
    sample = early[OFFSET:END]
    keys = {r["job_id"] for r in sample}
    require(OFFSET == PREVIOUS_END and len(early) == 7231 and len(keys) == END-OFFSET == JOBS*len(SEEDS)
            and seen.isdisjoint(keys), "Missing, duplicated or previously used source job")
    times = [int(r["submission_time"]) for r in early[OFFSET-1:END]]
    require(times == sorted(times) and all(int(r["duration"]) > 0 for r in sample), "Invalid arrival or work")
    for i, seed in enumerate(SEEDS):
        yield seed, sample[i*JOBS:(i+1)*JOBS]


def build(base, arena, create=False):
    """Reuse the frozen input generator with only the window and matrix constants changed."""
    previous = prior.BASE/"freeze.json"
    archived = read_json(previous)
    require(archived["source_end_exclusive"] == OFFSET and archived["holdout_sha256"] ==
            audit37.code("task3_8_holdout"), "Task 3.8 holdout mismatch")
    trace = audit37.code("task3_9_trace")
    with patch.multiple(prior, SEEDS=SEEDS, OFFSET=OFFSET, END=END, MIXES=MIXES, POLICIES=POLICIES,
                        CELLS=CELLS, windows=windows):
        plan = prior.build(base, arena, create)
    for name in ("previous_freeze_sha256", "holdout_sha256", "oracle", "versions", "source_sha256"):
        require(archived[name] == plan[name], f"Changed previous input or policy: {name}")
    plan.update(holdout38_freeze_sha256=digest(previous), holdout38_sha256=archived["holdout_sha256"],
                holdout_sha256=digest(Path(__file__)), trace39_sha256=trace)
    return plan


def verify(base=BASE, arena=ARENA):
    plan = read_json(base/"freeze.json")
    require(plan == build(base, arena), "Changed control design, instrumentation or inputs")
    return plan


def prepare(base=BASE, arena=ARENA):
    require(not any((base/k).exists() for k in ("freeze.json", "inputs", "runs")), "Use a fresh base")
    write_json(base/"freeze.json", build(base, arena, True))
    return verify(base, arena)


def replay_one(base, arena, index, sha):
    require(index in range(len(CELLS)) and digest(base/"freeze.json") == sha, "Unknown cell or freeze")
    plan = read_json(base/"freeze.json")
    require(digest(Path(__file__)) == plan["holdout_sha256"] and
            audit37.code("task3_9_trace") == plan["trace39_sha256"], "Worker or instrumentation drift")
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


def check_inputs(base, arena, meta, freeze, rates, plan):
    """Rebuild every row with the independent exact-arithmetic auditor."""
    with patch.multiple(prior, windows=windows, MIXES=MIXES):
        return prior.check_inputs(base, arena, meta, freeze, rates, plan)


def slot_digest(path):
    """Check the entire compressed stream. Slot-level decisions are audited separately."""
    with gzip.open(path, "rb") as stream:
        count = sum(1 for line in stream if line.strip())
    require(count > 0, "Empty decision-slot capture")
    return digest(path)


def audit(base=BASE, arena=ARENA, workers=3, fresh=False):
    plan = verify(base, arena)
    sha = digest(base/"freeze.json")
    meta, rates = audit37.primary.load_rates(arena, audit37.primary.ORACLE)
    sources = check_inputs(base, arena, meta, sha, rates, plan)
    items = []
    paths = {folder(base, c): c for c in CELLS}
    require(len(paths) == len(CELLS) == len(sources) == 16 and
            set(paths) == {p for p in (base/"runs").iterdir() if p.is_dir()}, "Missing or extra controls")
    for path, cell in paths.items():
        raw, nodes, labels, expected = sources[cell.mix, cell.load, cell.seed]
        run = audit37.load_run(path)
        audit37.check_manifest(run, cell, expected)
        audit37.check_jobs(run, raw, nodes, labels, rates)
        items.append((path, run, nodes, False))
    auditors = {name: audit37.code(name) for name in (*audit37.AUDIT_MODULES, "task3_8_holdout",
                                                        "task3_9_holdout", "task3_9_trace")}
    check = partial(prior.validate, cache=base/"ledger_cache", rates=rates, fresh=fresh,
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
    write_json(base/"audit.json", result)
    print("Verified", len(rows), "Share ledgers")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "audit", "one"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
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
