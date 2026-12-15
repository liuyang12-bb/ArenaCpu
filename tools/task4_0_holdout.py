"""Generate disjoint Task 4.0 arrivals and audit the uncapped Arena-Share controls."""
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
import task3_7_audit as audit37
from task3_7_matrix import ARENA, CAPACITY, Cell, CLOCK, JOBS, SOURCE, SPEC, TRACE, folder, inputs
import task3_8_holdout as generator
import task3_9_holdout as prior
from task3_9_holdout import SLOTS, slot_digest
from task3_9_slots import verify_slots

BASE = ROOT / "results/task4_0/holdout"
SEEDS = tuple(range(4001, 4009))
OFFSET, END = 5888, 7168
PREVIOUS_END = prior.END
MIXES = (90, 30)
POLICIES = ("share",)
CELLS = tuple(Cell(m, 3, 6, False, seed, "share") for seed in SEEDS for m in MIXES)


def windows(arena):
    """Use exactly the prior filter and exclude every earlier source ID, including 3.9."""
    with patch.multiple(prior, OFFSET=OFFSET, END=END, PREVIOUS_END=PREVIOUS_END, SEEDS=SEEDS):
        blocks = list(prior.windows(arena))
    yield from blocks


def build(base, arena, create=False):
    previous = prior.BASE/"freeze.json"
    archived = read_json(previous)
    require(archived["source_end_exclusive"] == OFFSET and archived["holdout_sha256"] == code("task3_9_holdout")
            and archived["holdout38_freeze_sha256"] == digest(generator.BASE/"freeze.json")
            and archived["trace39_sha256"] == code("task3_9_trace"), "Task 3.9 source or recorder drift")
    with patch.multiple(generator, SEEDS=SEEDS, OFFSET=OFFSET, END=END, MIXES=MIXES, POLICIES=POLICIES,
                        CELLS=CELLS, windows=windows):
        plan = generator.build(base, arena, create)
    require(archived["holdout38_sha256"] == plan["holdout_sha256"], "Changed workload generator")
    for key in ("previous_freeze_sha256", "oracle", "versions", "source_sha256", "task37_sha256",
                "matrix37_sha256", "inherited_matrix_sha256", "mixes", "settings", "capacity", "policies"):
        require(plan[key] == archived[key], f"Changed source or policy: {key}")
    plan.update(holdout39_freeze_sha256=digest(previous), holdout39_sha256=archived["holdout_sha256"],
                holdout38_freeze_sha256=archived["holdout38_freeze_sha256"],
                holdout38_sha256=archived["holdout38_sha256"], holdout_sha256=digest(Path(__file__)),
                trace39_sha256=archived["trace39_sha256"], slots39_sha256=code("task3_9_slots"))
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
