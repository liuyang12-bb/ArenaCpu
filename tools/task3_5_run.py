"""CPU-only Task 3.5. Reuse the frozen Philly launcher, executor and guard."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
import task3_2_allocate as allocation
import task3_4_run as baseline
import task3_4_policy as old
import task3_5_policy as policy
import task3_5_preview as preview

BASE = ROOT / "results/task3_5"
POLICIES = ("preview", "protect", "cpu_first", "combined", "fixed_ram")
SOURCES = dict(task35=Path(__file__), policy35=Path(policy.__file__), preview35=Path(preview.__file__),
               task34=Path(baseline.__file__), intervention=Path(old.__file__))


def versions():
    return {k + "_sha256": digest(v) for k, v in SOURCES.items()}


def execute(window, cpu, seed, name, out, arena):
    versions_now = versions()
    previous = read_json(baseline.BASE / "dev/freeze.json")
    if any(previous[k] != versions_now[k] for k in ("task34_sha256", "intervention_sha256")):
        raise ValueError("Task 3.4 source differs from the frozen controls")
    if window == "main":
        if read_json(BASE / "dev/freeze.json")["versions"] != versions_now:
            raise ValueError("Complete and freeze the development group before the main matrix")
    launcher = baseline.frozen.launcher
    replay, active = launcher.run, allocation.ActiveHosts
    ticks = []
    controller = None

    def measured_clock():
        # The frozen worker calls this function immediately before and after schedule().
        value = perf_counter()
        ticks.append(value)
        return value

    def configure(args):
        for k, v in versions_now.items():
            setattr(args, k, v)
        args.move_ram = name != "fixed_ram"
        return replay(args)

    def contracts(engine, move_ram):
        return active(engine, move_ram and name != "fixed_ram")

    def install(c, variant, admissions, log):
        nonlocal controller
        assert variant == name
        stream = stack.enter_context(gzip.open(out / "trials.jsonl.gz", "xt", encoding="utf-8", compresslevel=3))
        controller = policy.Experiment(c, name, log, stream)
        controller.install(admissions)

    with ExitStack() as stack:
        stack.enter_context(patch.object(launcher.runner, "perf_counter", measured_clock))
        stack.enter_context(patch.object(launcher, "run", configure))
        stack.enter_context(patch.object(allocation, "ActiveHosts", contracts))
        stack.enter_context(patch.object(old, "install", install))
        baseline.execute(window, cpu, seed, name, out, arena, False)
    durations = [end-start for start, end in zip(ticks[::2], ticks[1::2], strict=True)]
    metrics = read_json(out / "metrics.json")
    if len(durations) != metrics["rounds"] or abs(sum(durations)-metrics["schedule_total_wall_s"]) > 1e-6:
        raise ValueError("Round clock mismatch")
    write_json(out / "telemetry.json", controller.report(durations, out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=baseline.WINDOWS)
    p.add_argument("--out", type=Path, help="Directory for individual runs")
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--cpu", nargs="+", choices=(3, 6), type=int)
    p.add_argument("--seed", nargs="+", type=int)
    p.add_argument("--policy", choices=(*POLICIES, "reference"), nargs="+")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    dev = a.stage == "dev"
    cpus = a.cpu or ([6] if dev else [6, 3])
    seeds = a.seed or ([2901] if dev else range(3301, 3306))
    names = a.policy or POLICIES
    if "reference" in names and len(names) != 1:
        p.error("Run the logging-only reference separately")
    if a.workers < 1:
        p.error("Workers must be positive")
    out = (a.out or BASE / a.stage / ("reference" if "reference" in names else "runs")).resolve()
    arena = a.arena.resolve()
    cells = {(c, s, n): out / f"philly_c{c}_s{s}_{n}" for c in cpus for s in seeds for n in names}
    if a.one:
        if len(cells) != 1:
            p.error("Worker needs one cell")
        key, path = next(iter(cells.items()))
        return execute(a.stage, *key, path, arena)
    if any(d.exists() for d in cells.values()):
        p.error("Use fresh cell directories")

    def launch(key):
        c, seed, name = key
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), a.stage, "--one", "--cpu", str(c),
               "--seed", str(seed), "--policy", name, "--arena", str(arena), "--out", str(out)]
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
