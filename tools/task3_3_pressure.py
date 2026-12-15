"""Exploratory Helios timing sensitivity. Deliberately excluded from the primary matrix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest
from task3_3_matrix import BASE, ROOT, dirname, matrix
from task3_3_run import execute, options, launcher

FACTOR = 4
OUT = BASE / "pressure"


def compress(chunks):
    """Right-closed chunks compressed by integer factor, retaining all original jobs."""
    start = chunks[0][0].sub_time
    result = [[] for _ in range((len(chunks) + FACTOR - 1) // FACTOR)]
    for i, chunk in enumerate(chunks):
        for e in chunk:
            stamp = start + (e.sub_time - start + FACTOR - 1) // FACTOR
            idx = max(0, (stamp - start - 1) // 300)
            if idx != i // FACTOR:
                raise ValueError("Unexpected non-monotone Helios event stream")
            updated = e._replace(sub_time=stamp, deadline=e.deadline + stamp - e.sub_time)
            if updated.deadline - updated.sub_time != e.deadline - e.sub_time:
                raise ValueError("Deadline slack changed")
            result[idx].append(updated)
    return result


def replay(c, arena, out):
    args = options(c.trace, c.cpu, c.seed, c.policy, arena, out / dirname(c))
    args.rounds = (args.rounds + FACTOR - 1) // FACTOR
    args.arrival_factor = FACTOR
    args.pressure_sha256 = digest(Path(__file__))
    worker = launcher.runner.worker

    def compressed_worker(config):
        import cvxpy  # noqa: F401
        sys.path.insert(0, str(config.arena))
        from trace_manager import TraceManager
        original = TraceManager.load_trace

        def load(manager, name, *a, **kw):
            if name != args.trace_filename or args.trace_type != "helios":
                raise ValueError("Pressure test requires Helios")
            return compress(original(manager, name, *a, **kw))

        with patch.object(TraceManager, "load_trace", load):
            return worker(config)

    with patch.object(launcher.runner, "worker", compressed_worker):
        execute(args)


def main():
    cells = {dirname(c): c for c in matrix() if c.trace == "helios"}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--out", type=Path, default=OUT / "runs")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cells", nargs="+", choices=cells)
    p.add_argument("--one", choices=cells)
    args = p.parse_args()
    if args.one:
        replay(cells[args.one], args.arena, args.out)
        return
    selected = list(args.cells or cells)
    if len(set(selected)) != len(selected) or args.workers < 1:
        p.error("Choose unique cells and a positive worker count")
    for name in selected:
        path = args.out / name
        if path.exists() and any(path.iterdir()):
            p.error(f"Cannot overwrite {path}")

    def launch(name):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--one", name,
               "--arena", str(args.arena), "--out", str(args.out)]
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        print("Pressure start", name, flush=True)
        if subprocess.run(cmd, env=env).returncode:
            print("FAILED", name, flush=True)
            return name

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [name for name in pool.map(launch, selected) if name]
    if failed:
        raise SystemExit(f"Failed runs: {failed}")


if __name__ == "__main__":
    main()
