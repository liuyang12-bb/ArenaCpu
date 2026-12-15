"""Observe Arena's real Crius decision tables during Task 2.9 execution.

Each step records the pre-decision placement and a sparse node replacement
per option. GPU slot order is the order in the upstream node.gpu_list.
This module never feeds its estimates into scheduling or execution.
"""

import argparse
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from task2_8_prepare import ROOT, digest, read_json, require_checkout, write_json
import task2_9_simulate as runner


class Observer:
    def __init__(self, engine, stream):
        self.engine = engine
        self.scheduler = engine.scheduler
        self.stream = stream
        self.pool = self.scheduler.resource_interface.node_pool
        self.node = {key: n.alias for key, n in self.pool.items()}
        self.alias = {uid: r["job"] for uid, r in engine.records.items()}
        self.alias[""] = ""
        self.seq = 0
        self.step = None
        self.in_trial = False
        self.in_upgrade = False
        self.in_fit = False
        self.meters = Counter()
        self.last = {}

    def row(self, slots):
        return [self.alias.get(x["used_job_id"], str(x["used_job_id"])) for x in slots.values()]

    def full(self, table):
        return {self.node[n]: self.row(row) for n, row in table.items()
                if any(x["used_job_id"] for x in row.values())}

    def changes(self, table):
        # Each complete changed row retains the exact physical slot positions.
        return {self.node[n]: self.row(row) for n, row in table.items()
                if row != self.source.get(n)}

    def begin(self, kind, table, job=None):
        assert self.step is None
        self.source = table
        self.seq += 1
        self.step = dict(seq=self.seq, round=self.engine.round, kind=kind, target=job,
                         base=self.full(table), candidates=[], selected=None)
        self.best = {}
        self.pending_score = None
        self.meters[kind] += 1

    def emit(self):
        record = self.step
        self.meters[record["kind"] + "_options"] += len(record["candidates"])
        if record["selected"] is not None:
            self.meters[record["kind"] + "_selected"] += 1
        self.stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        self.step = self.source = None
        self.best = {}

    def install(self):
        sched = self.scheduler
        interface = sched.resource_interface
        trial = sched._running_jobs_upgrade_trial
        upgrade = sched._job_upgrade_search
        migrate = sched._migration_search
        delta = sched._get_delta_thr
        apply = interface.apply_sched
        fit = sched._fit_one_job
        show = sched._print_modification

        def watch_trial(*args, **kwargs):
            self.in_trial = True
            result = trial(*args, **kwargs)
            if self.step is not None:
                self.emit()  # Final pass with no positive choice
            self.in_trial = False
            return result

        def watch_upgrade(target_job, *args, **kwargs):
            assert self.in_trial
            if self.step is None:
                self.begin("upgrade", interface.get_crs_table())
                self.step["searched"] = []
            self.step["searched"].append(target_job.alias)
            self.in_upgrade = True
            self.target = target_job
            self.current_tables = []
            first = len(self.step["candidates"])
            result = upgrade(target_job, *args, **kwargs)
            self.in_upgrade = False
            assert self.pending_score is None
            if result[0]:
                idx, = [first + i for i, t in enumerate(self.current_tables) if t is result[1]]
                cand = self.step["candidates"][idx]
                assert cand["feasible"] and cand["gain"] == result[2]
                cand["job_best"] = True
                # Prevent id reuse before apply_sched chooses the winner.
                self.best[id(result[1])] = (idx, result[1])
            self.current_tables = []
            return result

        def watch_migrate(target_job, *args, **kwargs):
            result = migrate(target_job, *args, **kwargs)
            if self.in_upgrade:
                assert self.pending_score is None and self.target.uuid == target_job.uuid
                ok, moved, raw, relaxed, budget, table = result
                quota = target_job.resource_quota
                self.pending_score = dict(
                    job=target_job.alias, move="htc" if quota.gpu_type != self.target.resource_quota.gpu_type else "grow",
                    to=quota.gpu_type, cards=quota.gpu_num, feasible=bool(ok),
                    bubble_migration=bool(moved), relaxed=bool(relaxed), migration_gain=raw,
                    remaining_budget=budget, rows=self.changes(table) if ok else {})
                self.current_tables.append(table)
            return result

        def watch_gain(*args, **kwargs):
            value = delta(*args, **kwargs)
            # Only the outer post-migration call has a pending score.
            if self.in_upgrade and self.pending_score is not None:
                assert len(args) >= 7 and args[0].uuid == self.target.uuid
                self.pending_score.update(gain=value, locality=list(args[3]))
                self.step["candidates"].append(self.pending_score)
                self.pending_score = None
            return value

        def watch_apply(crs_table):
            if self.in_trial and self.step is not None:
                idx, table = self.best[id(crs_table)]
                assert table is crs_table
                self.step["selected"] = idx
                self.emit()
            return apply(crs_table)

        def watch_fit(crs_table, job, *args, **kwargs):
            kind = "restart" if job in sched.pending_job_queue else "arrival"
            self.begin(kind, crs_table, job.alias)
            self.in_fit = True
            self.fit_table = None
            result = fit(crs_table, job, *args, **kwargs)
            self.in_fit = False
            assert bool(result[0]) == (self.step["selected"] is not None)
            assert result[1] is self.fit_table
            self.emit()
            self.fit_table = None
            return result

        def watch_show(idx, fsb_plans, crs_table):
            # Upstream calls this once per successful fit with verbose=False.
            if self.in_fit:
                assert self.step["selected"] is None
                self.step["selected"] = idx
                self.fit_table = fsb_plans[idx].crs_table
                for p in fsb_plans:
                    self.step["candidates"].append(dict(job=self.step["target"], gain=p.gain,
                        move="fit", feasible=True, remaining_budget=p.global_mgrt_num,
                        rows=self.changes(p.crs_table)))
            return show(idx, fsb_plans, crs_table)

        assert not sched.verbose
        sched._running_jobs_upgrade_trial = watch_trial
        sched._job_upgrade_search = watch_upgrade
        sched._migration_search = watch_migrate
        sched._get_delta_thr = watch_gain
        sched._fit_one_job = watch_fit
        sched._print_modification = watch_show
        interface.apply_sched = watch_apply


def lookup(engine, path):
    """Export the unmodified GPU oracle after the last decision, including fallbacks."""
    by_model = {r["model_key"]: r for r in engine.records.values()}
    devices = {x.gpu_type: x.capacity for x in engine.scheduler.resource_interface.node_pool.values()}
    table = {}
    for key, rec in by_model.items():
        model = rec["family"] + "__" + key[len(rec["family"]) + 1:].rsplit("_", 1)[0]
        values = table[key] = {}
        for gpu, capacity in devices.items():
            for count in (1, 2, 4, 8, 16):
                for width in (1, 2, 4, 8, 16):
                    if width > min(capacity, count):
                        continue
                    locality = (width,) * (count // width)
                    sec = engine.gpu_time(model, rec["batch"], gpu, locality)
                    k = f"{len(locality)}_{gpu}_{len(locality)}_n_{width}_d"
                    if 0 < sec < 1e9:
                        values[k] = [rec["batch"] / sec, (key, k) in engine.exact]
    write_json(path, table)


def run(args):
    args.arena = args.arena.resolve()
    args.out = args.out.resolve()
    args.catalog = runner.CATALOG.resolve()
    args.skip_rounds = args.max_drain_rounds = 0
    args.input_map, args.overhead = "cards", "arena"
    for key in list(os.environ):
        if key.startswith("CRIUS_") or key in ("SCHED_POLICY", "DOWNGRADE_MAX_DEPTH"):
            del os.environ[key]
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / ".matplotlib"))
    catalog = read_json(args.catalog)
    require_checkout(args.arena, catalog["arena_commit"])
    if digest(args.arena / runner.OFFICIAL_DB) != runner.DB_SHA256:
        raise ValueError("Unexpected upstream database")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 before launch")
    if (args.out / "metrics.json").exists():
        raise FileExistsError("Choose a new output folder")
    args.out.mkdir(parents=True, exist_ok=True)
    os.chdir(args.arena)
    manifest = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    manifest.update(arena_commit=catalog["arena_commit"], catalog_sha256=digest(args.catalog),
        executor_sha256=digest(Path(runner.__file__)), observer_sha256=digest(Path(__file__)),
        topology_sha256=digest(args.arena / "resources/sim_cluster_spec.json"),
        trace_sha256=digest(args.arena / "traces/simulate_trace_philly.csv"),
        arena_db_sha256=runner.DB_SHA256, python=sys.version)
    if args.fast:
        import task3_0_fast
        manifest["fast_sha256"] = digest(Path(task3_0_fast.__file__))
    write_json(args.out / "run.json", manifest)
    start = perf_counter()
    base = runner.Execution
    folder = args.out

    class Instrumented(base):
        def __init__(self, sim, *args_, **kwargs):
            nonlocal engine
            if args.fast:
                task3_0_fast.install(sim)
            super().__init__(sim, *args_, **kwargs)
            engine = self

        def install(self, native):
            super().install(native)
            if args.observe:
                self.observer = Observer(self, stream)
                self.observer.install()
                write_json(folder / "nodes.json", {n.alias: [n.gpu_type, n.capacity]
                                                  for n in self.observer.pool.values()})

        def snapshot(self, native):
            super().snapshot(native)
            if self.round % 10 == 0 or self.round == args.rounds or self.round == 1:
                with (folder / "progress.log").open("a", encoding="utf8") as f:
                    print(self.round, round(perf_counter() - start, 2), len(self.scheduler.running_job_queue),
                          len(self.scheduler.pending_job_queue),
                          self.observer.seq if args.observe else 0, file=f)

    engine = None
    runner.Execution = Instrumented
    try:
        with gzip.open(folder / "decisions.jsonl.gz", "wt", compresslevel=2, encoding="utf8") as stream, \
                gzip.open(folder / "stdout.log.gz", "wt", compresslevel=1, encoding="utf8") as log, \
                (folder / "stderr.log").open("w", encoding="utf8") as err, \
                redirect_stdout(log), redirect_stderr(err):
            runner.worker(args)
            lookup(engine, folder / "gpu_rates.json")
            if args.observe:
                write_json(folder / "observation.json", dict(engine.observer.meters))
    finally:
        runner.Execution = base
    metrics = read_json(folder / "metrics.json")
    assert metrics["rounds"] == args.rounds and not metrics["gpu_runtime_modules"]
    manifest.update(wall_seconds=round(perf_counter() - start, 3), observation_complete=True)
    write_json(folder / "run.json", manifest)
    print(folder.name, manifest["wall_seconds"], "s", metrics["completed"], "/", metrics["submitted"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu", type=float, default=6)
    p.add_argument("--ram", type=float, default=62.5)
    p.add_argument("--percent", type=int, default=50)
    p.add_argument("--seed", type=int, default=2901)
    p.add_argument("--rounds", type=int, default=1440)
    p.add_argument("--supply", type=float, default=1.1)
    p.add_argument("--policy", choices=["prop", "share"], default="share")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--observe", action=argparse.BooleanOptionalAction, default=True)
    run(p.parse_args())
