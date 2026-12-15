"""Launch paired Preview and Arena-Share arms with or without a request-size cap."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
import task3_4_run as baseline
import task3_5_run as preview
import task3_7_matrix as matrix


def limit_growth(scheduler):
    """Suppress only doublings beyond the original request during native upgrades."""
    native = scheduler._job_upgrade_search

    def upgrade(target_job, global_mgrt_num, local_mgrt_num):
        before = scheduler.disable_scaling
        try:
            cap = scheduler._job_init_gpu_num_table[target_job.uuid]
            if 2*target_job.resource_quota.gpu_num > cap:
                scheduler.disable_scaling = True
            return native(target_job, global_mgrt_num, local_mgrt_num)
        finally:
            scheduler.disable_scaling = before

    scheduler._job_upgrade_search = upgrade


def assign(records, labels, percent):
    matrix.check(percent == 50 and set(records) == set(labels), "Label or identity mismatch")
    for key, record in records.items():
        record["template"] = labels[key]


def replay(base, arena, cell, freeze_sha):
    launcher = baseline.frozen.launcher
    out, source = matrix.folder(base, cell), matrix.inputs(base, cell)
    matrix.check(digest(base / "freeze.json") == freeze_sha, "Freeze mismatch")
    frozen = read_json(base / "freeze.json")
    meta = frozen["inputs"][source.name]
    matrix.check(meta == read_json(source / "meta.json") and
                 digest(source / matrix.TRACE) == meta["trace_sha256"] and
                 digest(source / matrix.SPEC) == meta["topology_sha256"] and
                 digest(source / "labels.json") == meta["labels_sha256"] and
                 frozen["task37_sha256"] == digest(Path(__file__)) and
                 frozen["matrix37_sha256"] == digest(Path(matrix.__file__)) and
                 preview.versions() == frozen["versions"], "Input or policy drift")
    worker, write, run = launcher.runner.worker, launcher.write_json, launcher.run
    ticks = []
    labels = read_json(source / "labels.json")
    guard = launcher.guarded.guard

    def guarded(scheduler, events):
        guard(scheduler, events)
        if cell.capped:
            limit_growth(scheduler)

    def assigned(records, percent, seed):
        matrix.check(seed == cell.seed, "Wrong seed")
        assign(records, labels, percent)

    def clock():
        tick = perf_counter()
        ticks.append(tick)
        return tick

    def configure(args):
        args.scenario = cell.scenario
        args.mix, args.load, args.capped = cell.mix, cell.load, cell.capped
        args.labels_sha256 = meta["labels_sha256"]
        args.window = "custom"
        args.original_trace_sha256 = digest(arena / "traces" / matrix.TRACE)
        args.original_topology_sha256 = digest(arena / "resources" / matrix.SPEC)
        args.freeze_sha256 = freeze_sha
        args.task37_sha256 = frozen["task37_sha256"]
        args.matrix37_sha256 = frozen["matrix37_sha256"]
        return run(args)

    def redirect(config):
        import cvxpy  # noqa: F401
        sys.path.insert(0, str(arena))
        import simulator
        read = simulator.read_json_content
        load = simulator.TraceManager.load_trace

        def topology(json_path):
            if Path(json_path) == Path("resources") / matrix.SPEC:
                return read(json_path=str(source / matrix.SPEC))
            return read(json_path=json_path)

        def trace(manager, name, *args, **kw):
            matrix.check(name == matrix.TRACE, "Unexpected reader")
            with patch.object(manager, "trace_dir", str(source)):
                chunks = load(manager, name, *args, **kw)
            matrix.check(len(chunks) == meta["rounds"] and sum(map(len, chunks)) == meta["jobs"],
                         "Arrival count or round mismatch")
            return chunks

        with patch.object(simulator.TraceManager, "load_trace", trace), \
                patch.object(simulator, "read_json_content", topology):
            return worker(config)

    def manifest(path, data):
        if path.name == "run.json":
            data.update(trace_sha256=meta["trace_sha256"], topology_sha256=meta["topology_sha256"])
        return write(path, data)

    with ExitStack() as stack:
        stack.enter_context(patch.object(launcher.guarded, "guard", guarded))
        stack.enter_context(patch.object(launcher.runner, "assign_classes", assigned))
        stack.enter_context(patch.dict(baseline.WINDOWS, custom=(0, meta["rounds"])))
        stack.enter_context(patch.object(launcher, "run", configure))
        stack.enter_context(patch.object(launcher, "write_json", manifest))
        stack.enter_context(patch.object(launcher.runner, "worker", redirect))
        key = ("custom", cell.cpu, cell.seed, cell.policy, out, arena)
        if cell.policy == "preview":
            preview.execute(*key)
            with gzip.open(out / "timing.jsonl.gz", "rt", encoding="utf-8") as f:
                durations = [json.loads(line)["schedule_s"] for line in f]
        else:
            stack.enter_context(patch.object(launcher.runner, "perf_counter", clock))
            baseline.execute(*key, False)
            durations = [end-start for start, end in zip(ticks[::2], ticks[1::2], strict=True)]
    metrics = read_json(out / "metrics.json")
    matrix.check(len(durations) == metrics["rounds"] and metrics["completed"] == meta["jobs"] and
                 abs(sum(durations) - metrics["schedule_total_wall_s"]) < 1e-6, "Incomplete schedule")
    write_json(out / "schedule.json", dict(durations_s=durations))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arena", type=Path, default=matrix.ARENA)
    p.add_argument("--base", type=Path, default=matrix.BASE)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--resume", action="store_true", help="Skip complete cells, refuse partial directories")
    p.add_argument("--one", type=int, help=argparse.SUPPRESS)
    p.add_argument("--sha", help=argparse.SUPPRESS)
    a = p.parse_args()
    base, arena = a.base.resolve(), a.arena.resolve()
    if a.one is not None:
        return replay(base, arena, matrix.CELLS[a.one], a.sha)
    if a.workers < 1:
        p.error("Require positive worker count")
    matrix.verify(base, arena)
    freeze_sha = digest(base / "freeze.json")
    queue = []
    for i, cell in enumerate(matrix.CELLS):
        path = matrix.folder(base, cell)
        if path.exists():
            if (not a.resume or not (path/"schedule.json").exists()
                    or read_json(path/"run.json")["freeze_sha256"] != freeze_sha):
                p.error(f"Existing or incomplete run at {path}")
        else:
            queue.append(i)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def launch(i):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--base", str(base),
               "--arena", str(arena), "--one", str(i), "--sha", freeze_sha]
        if subprocess.run(cmd, env=env).returncode:
            print("Failed", matrix.CELLS[i], flush=True)
            return i

    print(len(queue), "pending cells,", a.workers, "workers", flush=True)
    # Check loading and both instrumentation paths on the first block before scaling out.
    with ThreadPoolExecutor(max_workers=a.workers) as workers:
        for indices in (queue[:4], queue[4:]):
            failed = [i for i in workers.map(launch, indices) if i is not None]
            if failed:
                raise SystemExit(f"Failed cells {failed}")
    matrix.verify(base, arena)


if __name__ == "__main__":
    main()
