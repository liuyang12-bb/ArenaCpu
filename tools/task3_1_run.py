"""One fully drained Task 3.1 pairing cell. Start a fresh interpreter per run."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import gzip
import os
from pathlib import Path
import sys
from time import perf_counter

from task2_8_prepare import ROOT, digest, read_json, require_checkout, write_json
import task2_9_simulate as runner
import task3_0_fast as fast
import task3_0_fast_extra as extra
import task3_0_guarded as guarded


BASE = ROOT / "results/task3_1"
POLICIES = ("share", "prop", "host_aware", "gpu_norm", "idle", "host_upgrade", "host_arrival")


def quiet_round(engine):
    """Only omit CRS rebuilding and diagnostics if there cannot be a decision."""
    s = engine.scheduler
    if (s.submit_init_job_queue or s.ended_job_queue or s.in_profile_job_queue
            or s.enable_ddl or s.prepend_profile_overhead or s.resched_time_debt_table):
        return False
    for job in s.running_job_queue:
        rec = engine.records[job.uuid]
        if not runner.advance(rec["remaining_iterations"], rec["rate_iterations_per_s"],
                              engine.interval, rec["debt_s"])[0]:
            return False
    return True


def step_without_decision(engine):
    s = engine.scheduler
    engine.update()
    if s.ended_job_queue:
        raise RuntimeError("Missed a release event")
    s._update_timer()
    s._update_queue_time_table()
    s._update_executed_time_table()
    engine.reschedules.clear()


def run(args):
    for key in list(os.environ):
        if key.startswith("CRIUS_") or key in {"SCHED_POLICY", "DOWNGRADE_MAX_DEPTH"}:
            del os.environ[key]
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / ".matplotlib"))
    if os.environ.get("PYTHONHASHSEED") != "0" or not __debug__:
        raise ValueError("Use PYTHONHASHSEED=0 with assertions enabled")
    args.arena = args.arena.resolve()
    args.catalog = runner.CATALOG.resolve()
    catalog = read_json(args.catalog)
    require_checkout(args.arena, catalog["arena_commit"])
    if digest(args.arena / runner.OFFICIAL_DB) != runner.DB_SHA256:
        raise ValueError("Unexpected official database")
    policy = args.policy
    new_policy = policy not in ("prop", "share")
    folder = args.out = args.out.resolve()
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Use a fresh directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(args.arena)
    manifest = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    args.policy = "prop" if policy == "prop" else "share"
    manifest.update(execution_policy=args.policy, fast=True, arena_commit=catalog["arena_commit"],
                    catalog_sha256=digest(args.catalog), arena_db_sha256=runner.DB_SHA256,
                    topology_sha256=digest(args.arena / "resources/sim_cluster_spec.json"),
                    trace_sha256=digest(args.arena / "traces/simulate_trace_philly.csv"),
                    executor_sha256=digest(Path(runner.__file__)), fast_sha256=digest(Path(fast.__file__)),
                    fast_extra_sha256=digest(Path(extra.__file__)), guard_sha256=digest(Path(guarded.__file__)),
                    launcher_sha256=digest(Path(__file__)), python=sys.version)
    if new_policy:
        import task3_1_policy
        manifest["policy_sha256"] = digest(Path(task3_1_policy.__file__))
    write_json(folder / "run.json", manifest)
    base = runner.Execution
    swaps = []
    start = perf_counter()

    class Replay(base):
        def __init__(self, sim, *args_, **kwargs):
            nonlocal engine
            fast.install(sim)
            extra.install(sim)
            guarded.guard(sim.scheduler, swaps)
            super().__init__(sim, *args_, **kwargs)
            engine = self
            self.skipped = 0
            self.controller = None

        def install(self, native):
            super().install(native)
            if new_policy:
                self.controller = task3_1_policy.install(self, policy, decisions)
            original = self.scheduler.schedule

            def schedule():
                if args.fast_quiet and quiet_round(self):
                    self.skipped += 1
                    return step_without_decision(self)
                if self.controller is not None:
                    self.controller.before_round()
                return original()

            self.scheduler.schedule = schedule

        def snapshot(self, native):
            super().snapshot(native)
            if self.round == 1 or self.round == args.rounds or self.round % (50 if self.round < 2000 else 1000) == 0:
                print(self.round, round(perf_counter() - start, 2), len(self.scheduler.running_job_queue),
                      len(self.scheduler.pending_job_queue), self.skipped, len(swaps), file=progress, flush=True)

    engine = None
    runner.Execution = Replay
    try:
        with gzip.open(folder / "decisions.jsonl.gz", "wt", compresslevel=3, encoding="utf8") as decisions, \
                gzip.open(folder / "stdout.log.gz", "wt", compresslevel=1, encoding="utf8") as log, \
                (folder / "stderr.log").open("w", encoding="utf8") as err, \
                (folder / "progress.log").open("w", encoding="utf8") as progress, \
                redirect_stdout(log), redirect_stderr(err):
            runner.worker(args)
    finally:
        runner.Execution = base
        write_json(folder / "swap_events.json", swaps)
    metrics = read_json(folder / "metrics.json")
    if metrics["stop_reason"] != "drained" or metrics["completed"] != metrics["submitted"]:
        raise RuntimeError("Incomplete drain, exclude this run")
    manifest.update(wall_seconds=round(perf_counter() - start, 3), swap_exceptions=len(swaps),
                    quiet_rounds=engine.skipped)
    write_json(folder / "policy.json", engine.controller.stats() if engine.controller else {})
    write_json(folder / "run.json", manifest)
    print(folder.name, manifest["wall_seconds"], "s", metrics["completed"], "jobs",
          metrics["rounds"], "rounds", len(swaps), "swap exceptions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--rounds", type=int, default=1440)
    p.add_argument("--cpu", type=int, choices=(3, 6), default=6)
    p.add_argument("--seed", type=int, default=2901)
    p.add_argument("--fast-quiet", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(percent=50, supply=1.1, input_map="cards", overhead="arena", skip_rounds=0,
                   ram=62.5, max_drain_rounds=250000)
    run(p.parse_args())
