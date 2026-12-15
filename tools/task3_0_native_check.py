"""Check indexed native Crius placements against the Task 2.7 archived run."""

import argparse
from contextlib import redirect_stdout
from gzip import open as gzip_open
from itertools import count
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from uuid import UUID

from task2_8_prepare import ROOT, digest, read_json, require_checkout, write_json
from task2_8_run_arena import DB_SHA256, OFFICIAL_DB
from task2_9_profiles import CATALOG
from task2_9_simulate import Execution, HostModel, make_records
import task3_0_fast


def compare(arena, rounds, output, extra=False):
    catalog = read_json(CATALOG)
    require_checkout(arena, catalog["arena_commit"])
    if digest(arena / OFFICIAL_DB) != DB_SHA256:
        raise ValueError("Unrecognized profiling database")
    if not 1 <= rounds <= 2000 or os.environ.get("PYTHONHASHSEED") != "0" or not __debug__:
        raise ValueError("Use 1..2000 rounds, PYTHONHASHSEED=0 and assertions enabled")
    archive = ROOT / "results/task2_7/crius_2000_instrumented"
    for key in list(os.environ):
        if key.startswith("CRIUS_") or key in {"SCHED_POLICY", "DOWNGRADE_MAX_DEPTH"}:
            del os.environ[key]
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / ".matplotlib"))
    os.chdir(arena)
    import cvxpy  # initialize before importing the Windows simulator
    sys.path.insert(0, str(arena))
    import simulator
    from macro import macro_def as macro

    serial = count(1)
    simulator.uuid = SimpleNamespace(uuid1=lambda: UUID(int=next(serial)))
    with open(os.devnull, "w") as sink, redirect_stdout(sink), \
            gzip_open(archive / "round_state.jsonl.gz", "rt") as states, \
            gzip_open(archive / "state_proofs.jsonl.gz", "rt") as proofs:
        sim = simulator.Simulator(policy="crius", trace_type="philly", enable_alpa=True, sched_with_opt=True)
        task3_0_fast.install(sim)
        if extra:
            import task3_0_fast_extra
            task3_0_fast_extra.install(sim)
        trace = sim._load_trace()
        sched = sim.scheduler
        sched.init_timer(trace[0][0].sub_time)
        records = make_records(trace[:rounds], sched, macro.ITER_NUM_SCALE_FACTOR_SIM, catalog, 50, 2901, 1.10, True)
        host = HostModel(catalog, "native", 6, 62.5, "cards")
        engine = Execution(sim, host, records, macro.SCHEDULING_INTERVAL, lambda cards: 0, sink)
        engine.exact = {(r["model_key"], r["device_key"]) for r in catalog["optimal"]}
        engine.install(True)
        start = perf_counter()
        for i in range(rounds):
            sim._submit_jobs(trace[i])
            sched.schedule()
            engine.snapshot(True)
            ref = json.loads(next(states))
            proof = json.loads(next(proofs))
            actual = sorted([sched.resource_interface.node_pool[n].alias, j.alias, len(gpus)]
                            for j in sched.running_job_queue for n, gpus in j.resource_alloc.node_to_gpu_table.items())
            if sorted(ref["allocations"]) != actual:
                raise AssertionError(f"Placement mismatch at round {i}")
            if sorted(proof["running_aliases"]) != sorted(j.alias for j in sched.running_job_queue):
                raise AssertionError(f"Running aliases mismatch at round {i}")
            if i % 30 == 0 or i == rounds - 1:
                print(i, perf_counter() - start, len(sched.pending_job_queue), file=sys.stderr, flush=True)
    report = {
        "policy": "native_crius",
        "arena_commit": catalog["arena_commit"],
        "fast_sha256": digest(Path(task3_0_fast.__file__)),
        "reference": str(archive.relative_to(ROOT).as_posix()),
        "rounds_compared": rounds,
        "mismatched_node_job_card_allocations": 0,
        "mismatched_running_alias_sets": 0,
    }
    if extra:
        report["fast_extra_sha256"] = digest(Path(task3_0_fast_extra.__file__))
    write_json(output, report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    parser.add_argument("--rounds", type=int, default=1440)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "results/task3_0/native_validation.json")
    args = parser.parse_args()
    compare(args.arena.resolve(), args.rounds, args.out.resolve(), args.extra)
