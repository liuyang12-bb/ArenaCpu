"""Task 3.2: matched host allocation, queue protection and memory sensitivity runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from task3_2_run import BASE, ROOT


def matrix():
    for seed in (2901, 2902, 2903):
        for cpu in (3, 6):
            strategies = ["joint", "joint_queue", "joint_retry"]
            if seed == 2901:
                strategies.extend(["queue_only", "retry_only"])
            for name in strategies:
                yield cpu, seed, name, 62.5
    for name in ("host_rank", "cpu_only", "joint"):
        yield 12, 2901, name, 93.75
    # Extended control for the incremental effect of active host allocation.
    for seed in (2902, 2903):
        for cpu in (3, 6):
            yield cpu, seed, "retry_only", 62.5
    for seed in (2901, 2902, 2903):
        yield 3, seed, "reserve_retry", 62.5


def dirname(cell):
    c, seed, policy, ram = cell
    return f"r1440_c{c}_m{str(ram).replace('.', 'p')}_s{seed}_{policy}"


def launch(cell, args):
    cpu, seed, policy, ram = cell
    folder = args.out / dirname(cell)
    program = "task3_2_retry.py" if "retry" in policy else "task3_2_run.py"
    if policy == "reserve_retry":
        program, policy = "task3_2_reserve.py", "joint_queue"
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, "-B", str(ROOT / "tools" / program), policy, "--arena", str(args.arena),
           "--cpu", str(cpu), "--ram", str(ram), "--seed", str(seed), "--out", str(folder)]
    print("Start", folder.name, flush=True)
    result = subprocess.run(cmd, env=env)
    return folder.name if result.returncode else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE / "runs")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--cells", nargs="+", choices=[dirname(c) for c in matrix()])
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Need at least one worker")
    cells = [c for c in matrix() if not args.cells or dirname(c) in args.cells]
    if args.list:
        print("\n".join(map(dirname, cells)))
        return
    for cell in cells:
        path = args.out / dirname(cell)
        if path.exists() and any(path.iterdir()):
            p.error(f"Refusing to overwrite {path}. Choose --out or select fresh --cells.")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [n for n in pool.map(lambda c: launch(c, args), cells) if n]
    if failed:
        raise SystemExit(f"Failed runs: {failed}")


if __name__ == "__main__":
    main()
