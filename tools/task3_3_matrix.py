"""Frozen four-policy matrix for the held-out Arena workloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple

from task3_3_run import BASE, ROOT, POLICIES, TRACES

SEEDS = tuple(range(3301, 3306))


class Cell(NamedTuple):
    trace: str
    cpu: int
    seed: int
    policy: str


def matrix():
    for seed in SEEDS:
        for trace in TRACES:
            for cpu in (6, 3):
                for policy in POLICIES:
                    yield Cell(trace, cpu, seed, policy)


def dirname(cell):
    return f"{cell.trace}_c{cell.cpu}_s{cell.seed}_{cell.policy}"


def launch(cell, args):
    name = dirname(cell)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, "-B", str(ROOT / "tools/task3_3_run.py"), cell.trace, cell.policy,
           "--cpu", str(cell.cpu), "--seed", str(cell.seed), "--arena", str(args.arena),
           "--out", str(args.out / name)]
    print("Start", name, flush=True)
    result = subprocess.run(cmd, env=env)
    if result.returncode:
        print("FAILED", name, result.returncode, flush=True)
        return name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE / "runs")
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cells", nargs="+", choices=[dirname(c) for c in matrix()])
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    cells = [c for c in matrix() if not args.cells or dirname(c) in args.cells]
    if args.list:
        print("\n".join(map(dirname, cells)))
        return
    if args.workers < 1:
        p.error("Need positive worker count")
    for cell in cells:
        path = args.out / dirname(cell)
        if path.exists() and any(path.iterdir()):
            p.error(f"Refusing to overwrite {path}. Use --out or --cells.")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [x for x in pool.map(lambda c: launch(c, args), cells) if x]
    if failed:
        raise SystemExit(f"Failed runs: {failed}")


if __name__ == "__main__":
    main()
