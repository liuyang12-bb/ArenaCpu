"""Task 3.4 paired CPU-only Philly replays. Always start one interpreter per cell."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, write_json
import task3_1_policy as scoring
import task3_3_run as frozen
import task3_3_small_checked as checked

BASE = ROOT / "results/task3_4"
POLICIES = (*frozen.POLICIES, "admit", "recover", "combined")
WINDOWS = {"dev": (0, 1440), "main": (2000, 3716)}


def execute(window, cpu, seed, name, out, arena, shadow):
    launcher = frozen.launcher
    prior = name if name in frozen.POLICIES else "joint_retry"
    args = frozen.options("philly", cpu, seed, prior, arena, out)
    frozen.verify_frozen(args)
    args.skip_rounds, args.rounds = WINDOWS[window]
    args.policy, args.shadow = name, shadow
    args.task34_sha256 = digest(Path(__file__))
    if not shadow:
        import task3_4_policy as policy
        args.intervention_sha256 = digest(Path(policy.__file__))
    guard, write, standard = launcher.guarded.guard, launcher.write_json, scoring.install
    events = []

    def install_guard(sched, swaps):
        guard(sched, swaps)
        native = sched._is_no_infeasible_job

        def record(changes):
            events.append(dict(timer=sched.global_timer,
                               changes=[[kind, sched.get_job_by_uuid(info[0]).alias, *info[1:]]
                                        for kind, info in changes]))
        sched._is_no_infeasible_job = lambda mdf_queue: checked.double_check(native, mdf_queue, record)

    def manifest(path, data):
        if path.name == "run.json":
            data.update(final_state_sha256=digest(Path(checked.__file__)), invalid_candidates=len(events))
            write_json(path.parent / "rejections.json", events)
        return write(path, data)

    def install(engine, variant, decisions):
        assert name == variant
        source = {"host_rank": "host_rank", "retry_only": "queue_only"}.get(name, "joint_queue")
        controller = frozen.experiment.augment(engine, standard(engine, "host_aware", decisions), source)
        if name != "host_rank":
            admissions = stack.enter_context((out / "admissions.jsonl").open("x", encoding="utf8"))
            if shadow:
                frozen.retry.install_retry(engine, controller, admissions)
            else:
                log = stack.enter_context(gzip.open(out / "events.jsonl.gz", "xt", encoding="utf8"))
                policy.install(controller, name, admissions, log)
        return controller

    with ExitStack() as stack:
        stack.enter_context(patch.object(launcher.guarded, "guard", install_guard))
        stack.enter_context(patch.object(launcher, "write_json", manifest))
        stack.enter_context(patch.object(scoring, "install", install))
        launcher.run(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", choices=WINDOWS)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--cpu", nargs="+", type=int, choices=(3, 6), default=[6])
    p.add_argument("--seed", nargs="+", type=int)
    p.add_argument("--policy", nargs="+", choices=POLICIES, default=POLICIES)
    p.add_argument("--shadow", action="store_true", help="original, uninstrumented controls only")
    p.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    seeds = a.seed or ([2901] if a.window == "dev" else range(3301, 3306))
    out = (a.out or BASE / a.window / ("shadow" if a.shadow else "runs")).resolve()
    arena = a.arena.resolve()
    cells = {(cpu, seed, name): out / f"philly_c{cpu}_s{seed}_{name}"
             for cpu in a.cpu for seed in seeds for name in a.policy}
    if a.workers < 1 or (a.shadow and not set(a.policy) <= set(frozen.POLICIES)):
        p.error("Use positive workers; shadow mode requires a control policy")
    if a.one:
        if len(cells) != 1:
            p.error("Worker can only replay one cell")
        key, folder = next(iter(cells.items()))
        return execute(a.window, *key, folder, arena, a.shadow)
    if any(path.exists() for path in cells.values()):
        p.error("Use fresh cell directories")

    def launch(key):
        cpu, seed, name = key
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), a.window, "--one",
               "--cpu", str(cpu), "--seed", str(seed), "--policy", name,
               "--arena", str(arena), "--out", str(out)] + (["--shadow"] if a.shadow else [])
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        print("Start", key, flush=True)
        if subprocess.run(cmd, env=env).returncode:
            return key

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        failed = [key for key in pool.map(launch, cells) if key]
    if failed:
        raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
