"""Replay the small-job study with an additional final-state feasibility check."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest, write_json
import task3_3_small as study

DEFAULT = study.BASE / "small_checked"


def double_check(original, changes, rejected):
    """Retain every native rejection. Test each changed job's last operation once."""
    if not original(changes):
        return False
    last = {info[0]: (kind, info) for kind, info in changes}
    if len(last) == len(changes) or original(list(last.values())):
        return True
    rejected(changes)
    return False


def replay(cell, arena, folder, factor):
    launcher = study.frozen.launcher
    base, write = launcher.guarded.guard, launcher.write_json
    events = []
    version = digest(Path(__file__))

    def install(sched, swaps):
        base(sched, swaps)
        native = sched._is_no_infeasible_job

        def record(changes):
            events.append(dict(timer=sched.global_timer,
                               changes=[[kind, sched.get_job_by_uuid(info[0]).alias, *info[1:]]
                                        for kind, info in changes]))

        sched._is_no_infeasible_job = lambda mdf_queue: double_check(native, mdf_queue, record)

    def manifest(path, info):
        if path.name == "run.json":
            info.update(final_state_sha256=version, invalid_candidates=len(events))
            write_json(path.parent / "rejections.json", events)
        return write(path, info)

    with patch.object(launcher.guarded, "guard", install), patch.object(launcher, "write_json", manifest):
        study.replay(cell, arena, folder, factor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arena", type=Path, default=study.ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--factor", type=int, choices=study.FACTORS)
    p.add_argument("--one", choices=study.CELLS, help=argparse.SUPPRESS)
    args = p.parse_args()
    arena, out = args.arena.resolve(), args.out.resolve()
    if args.one:
        replay(study.CELLS[args.one], arena, out / f"x{args.factor}", args.factor)
        return
    factors = (args.factor,) if args.factor else study.FACTORS
    if args.workers < 1 or any((out / f"x{n}").exists() for n in factors):
        p.error("Expected a positive worker count and fresh output folders")
    for n in factors:
        study.prepare(arena, out / f"x{n}/inputs", n)

    def launch(key):
        n, name = key
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--one", name,
               "--factor", str(n), "--arena", str(arena), "--out", str(out)]
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        print("Start", n, name, flush=True)
        if subprocess.run(cmd, env=env).returncode:
            return key

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [key for key in pool.map(launch, [(n, k) for n in factors for k in study.CELLS]) if key]
    if failed:
        raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
