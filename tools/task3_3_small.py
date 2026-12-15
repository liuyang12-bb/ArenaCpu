"""Run the exploratory 1-4 GPU Helios workload on a quarter-sized Arena cluster."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task3_3_matrix import BASE, ROOT, Cell, dirname
import task3_3_run as frozen

OUT = BASE / "small"
FACTORS = (1, 4, 8)
SEEDS = range(3311, 3316)
TRACE = "simulate_trace_venus.csv"
SPEC = "sim_cluster_spec.json"
CELLS = {dirname(c): c for s in SEEDS for p in frozen.POLICIES for c in [Cell("helios", 6, s, p)]}


def transform(rows, factor):
    if factor not in FACTORS:
        raise ValueError("Unexpected arrival factor")
    kept = [r for r in rows if int(r["num_gpu"]) in (1, 2, 4)]
    start = int(kept[0]["submission_time"])
    for r in kept:
        t = int(r["submission_time"])
        stamp = start + (t - start + factor - 1) // factor
        yield dict(r, submission_time=str(stamp), deadline=str(Decimal(r["deadline"]) + stamp - t))


def prepare(arena, inputs, factor):
    with (arena / "traces" / TRACE).open(encoding="utf-8-sig", newline="") as f:
        rows = list(transform(csv.DictReader(f), factor))
    if len(rows) != 256 or len(set(r["job_id"] for r in rows)) != 256:
        raise ValueError("Unexpected Helios job population")
    spec, = read_json(arena / "resources" / SPEC)
    if any(c["node_num"] % 4 for c in spec.values()):
        raise ValueError("Node counts must divide exactly")
    inputs.mkdir(parents=True, exist_ok=False)
    write_json(inputs / SPEC, [{g: dict(c, node_num=c["node_num"] // 4) for g, c in spec.items()}])
    with (inputs / TRACE).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(cell, arena, folder, factor):
    inputs = folder / "inputs"
    with (inputs / TRACE).open(encoding="utf-8", newline="") as f:
        times = [int(row["submission_time"]) for row in csv.DictReader(f)]
    if times != sorted(times) or len(times) != 256:
        raise ValueError("Unexpected input times")
    args = frozen.options(*cell, arena, folder / "runs" / dirname(cell))
    args.rounds = max(1, (times[-1] - times[0] + 299) // 300)
    args.arrival_factor = factor
    args.small_sha256 = digest(Path(__file__))
    args.original_topology_sha256 = digest(arena / "resources" / SPEC)
    args.original_trace_sha256 = digest(arena / "traces" / TRACE)
    worker, write = frozen.launcher.runner.worker, frozen.launcher.write_json

    def redirected(config):
        import cvxpy  # noqa: F401
        sys.path.insert(0, str(config.arena))
        import simulator
        reader = simulator.read_json_content

        def read_spec(json_path):
            if Path(json_path) == Path("resources") / SPEC:
                return reader(json_path=str(inputs / SPEC))
            return reader(json_path=json_path)

        # Simulator.__init__ resets CRIUS_TRACE_DIR. Redirect its reader at load time.
        load = simulator.TraceManager.load_trace

        def load_small(manager, name, *a, **kw):
            if name != TRACE:
                raise ValueError("Expected Helios")
            with patch.object(manager, "trace_dir", str(inputs)):
                return load(manager, name, *a, **kw)

        with patch.object(simulator.TraceManager, "load_trace", load_small), \
                patch.object(simulator, "read_json_content", read_spec):
            return worker(config)

    def manifest(path, data):
        if path.name == "run.json":
            data.update(topology_sha256=digest(inputs / SPEC), trace_sha256=digest(inputs / TRACE))
        return write(path, data)

    with patch.dict(frozen.COUNTS, helios=256), \
            patch.object(frozen.launcher.runner, "worker", redirected), \
            patch.object(frozen.launcher, "write_json", manifest):
        frozen.execute(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--factor", type=int, choices=FACTORS)
    p.add_argument("--one", choices=CELLS, help=argparse.SUPPRESS)
    args = p.parse_args()
    arena, out = args.arena.resolve(), args.out.resolve()
    if args.one:
        if not args.factor:
            p.error("A worker needs a factor")
        replay(CELLS[args.one], arena, out / f"x{args.factor}", args.factor)
        return
    if args.workers < 1:
        p.error("Use a positive worker count")
    factors = (args.factor,) if args.factor else FACTORS
    for factor in factors:
        if (out / f"x{factor}").exists():
            p.error("Existing experiment, choose a fresh --out")
    for factor in factors:
        prepare(arena, out / f"x{factor}/inputs", factor)

    def launch(key):
        factor, name = key
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--one", name,
               "--factor", str(factor), "--arena", str(arena), "--out", str(out)]
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        print("Start", factor, name, flush=True)
        if subprocess.run(cmd, env=env).returncode:
            return key

    keys = [(factor, name) for factor in factors for name in CELLS]
    if launch(keys[0]):
        raise SystemExit("Initial replay failed")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [key for key in pool.map(launch, keys[1:]) if key]
    if failed:
        raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
