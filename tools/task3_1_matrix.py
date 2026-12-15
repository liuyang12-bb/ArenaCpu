"""Launch independent Task 3.1 cells. No overwrites, one interpreter per cell."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

from task3_1_run import BASE, POLICIES, ROOT


def matrix():
    for rounds in (1440, 240):
        for seed in ((2901, 2902, 2903) if rounds == 1440 else (2901,)):
            policies = POLICIES if rounds == 1440 else POLICIES[:5]
            if seed == 2901:
                policies = (*policies, "host_rank")
                if rounds == 1440:
                    policies = (*policies, "gpu_rank")
            else:
                policies = ("share", "host_aware", "host_rank")
            for policy in policies:
                for cpu in (3, 6):
                    yield f"r{rounds}_c{cpu}_s{seed}_{policy}", rounds, cpu, seed, policy


def launch(cell, args):
    name, rounds, cpu, seed, policy = cell
    dest = args.out / name
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    special = {"host_rank": "task3_1_rank.py", "gpu_rank": "task3_1_gpu_rank.py"}
    entry = ([str(ROOT / "tools" / special[policy])] if policy in special
             else [str(ROOT / "tools/task3_1_run.py"), policy])
    cmd = [sys.executable, "-B", *entry,
           "--out", str(dest), "--arena", str(args.arena), "--rounds", str(rounds),
           "--cpu", str(cpu), "--seed", str(seed)]
    print(f"Start {name}", flush=True)
    proc = subprocess.run(cmd, env=env)
    if proc.returncode:
        print(f"Failed {name} with status {proc.returncode}", flush=True)
        return name
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, default=BASE / "runs")
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--cells", nargs="+", choices=[c[0] for c in matrix()])
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Choose at least one worker")
    selected = [c for c in matrix() if not args.cells or c[0] in args.cells]
    if args.list:
        print("\n".join(c[0] for c in selected))
        return
    for name, *_ in selected:
        path = args.out / name
        if path.exists() and any(path.iterdir()):
            p.error(f"Refusing to overwrite {path}. Choose --out or select fresh --cells.")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [name for name in pool.map(lambda cell: launch(cell, args), selected) if name]
    if failed:
        raise SystemExit(f"Incomplete runs: {failed}")


if __name__ == "__main__":
    main()
