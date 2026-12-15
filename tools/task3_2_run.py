"""One CPU-only replay with optional node-level allocation and pending queue protection."""
import argparse
from collections import Counter
from pathlib import Path

from task2_8_prepare import ROOT, digest
from task3_1_run import run
import task3_1_rank as rank
import task3_1_policy as policy
import task3_2_allocate as allocation

BASE = ROOT / "results/task3_2"
POLICIES = ("host_rank", "cpu_only", "joint", "queue_only", "joint_queue")


def protect_pending(scheduler, counts):
    """Keep the upstream placement and restart passes. Suppress only growth while waiting."""
    trial = scheduler._running_jobs_upgrade_trial

    def protect(*args, **kwargs):
        if not scheduler.pending_job_queue:
            return trial(*args, **kwargs)
        counts["protected_trials"] += 1
        original = scheduler.disable_scaling
        try:
            scheduler.disable_scaling = True
            return trial(*args, **kwargs)
        finally:
            scheduler.disable_scaling = original

    scheduler._running_jobs_upgrade_trial = protect


def augment(engine, controller, name):
    s = engine.scheduler
    rank.allow_nonpositive(s)
    counts = Counter()
    if name in ("queue_only", "joint_queue"):
        protect_pending(s, counts)
    active = None
    if name in ("cpu_only", "joint", "joint_queue"):
        active = allocation.ActiveHosts(engine, move_ram=name != "cpu_only")
        before, snapshot = controller.before_round, engine.snapshot
        dirty = True

        def mark():
            nonlocal dirty
            dirty = True
            before()

        def execute(native):
            nonlocal dirty
            if dirty:
                active.allocate()
                dirty = False
            return snapshot(native)

        controller.before_round = mark
        engine.snapshot = execute
    original_stats = controller.stats

    def stats():
        return dict(original_stats(), protection=dict(counts), allocation=active.stats() if active else {})

    controller.stats = stats
    return controller


def execute(args):
    standard = policy.install

    def install(engine, name, decisions):
        return augment(engine, standard(engine, "host_aware", decisions), name)

    policy.install = install
    try:
        run(args)
    finally:
        policy.install = standard


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--rounds", type=int, default=1440)
    p.add_argument("--cpu", type=int, choices=(3, 6, 12), required=True)
    p.add_argument("--ram", type=float, choices=(62.5, 93.75), default=62.5)
    p.add_argument("--seed", type=int, default=2901)
    p.set_defaults(percent=50, supply=1.1, input_map="cards", overhead="arena", skip_rounds=0,
                   max_drain_rounds=250000, fast_quiet=True, min_rate_ratio=allocation.FLOOR,
                   diagnostic_sha256=digest(Path(rank.__file__)), allocator_sha256=digest(Path(allocation.__file__)),
                   task32_sha256=digest(Path(__file__)))
    return p


if __name__ == "__main__":
    execute(arguments().parse_args())
