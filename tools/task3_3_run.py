"""One held-out replay. Route the frozen executor to an official Arena trace."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json
import task3_1_run as launcher
import task3_2_run as experiment
import task3_2_retry as retry

TRACES = {
    "philly": ("simulate_trace_philly.csv", 2000, 3716),
    "helios": ("simulate_trace_venus.csv", 0, 282),
    "pai": ("simulate_trace_pai.csv", 0, 327),
}
COUNTS = {"philly": 952, "helios": 438, "pai": 125}
POLICIES = ("joint_retry", "share", "host_rank", "retry_only")
BASE = ROOT / "results/task3_3"


def options(trace, cpu, seed, policy, arena, out):
    filename, skip, rounds = TRACES[trace]
    source = {"joint_retry": "joint_queue", "retry_only": "queue_only"}.get(policy, "host_rank")
    args = experiment.arguments().parse_args([
        source, "--cpu", str(cpu), "--seed", str(seed), "--rounds", str(rounds),
        "--arena", str(arena), "--out", str(out)])
    args.trace_type, args.trace_filename, args.skip_rounds = trace, filename, skip
    args.policy = policy
    args.task33_sha256 = digest(Path(__file__))
    if policy in ("joint_retry", "retry_only"):
        args.retry_sha256 = digest(Path(retry.__file__))
    return args


def verify_frozen(args):
    source = ROOT / "results/task3_2/runs/r1440_c6_m62p5_s2901_joint_retry/run.json"
    ref = read_json(source)
    for k in ("input_map", "percent", "ram", "supply", "overhead", "max_drain_rounds",
              "fast_quiet", "min_rate_ratio", "task32_sha256", "allocator_sha256", "diagnostic_sha256"):
        if getattr(args, k) != ref[k]:
            raise ValueError(f"Changed Task 3.2 setting: {k}")
    files = dict(retry="task3_2_retry", executor="task2_9_simulate", launcher="task3_1_run",
                 policy="task3_1_policy", guard="task3_0_guarded", fast="task3_0_fast",
                 fast_extra="task3_0_fast_extra")
    for key, name in files.items():
        if digest(ROOT / "tools" / (name + ".py")) != ref[key + "_sha256"]:
            raise ValueError(f"Changed Task 3.2 component: {name}")
    if digest(launcher.runner.CATALOG) != ref["catalog_sha256"]:
        raise ValueError("Changed host profiles")


def execute(args):
    verify_frozen(args)
    trace = args.trace_type
    trace_sha = digest(args.arena.resolve() / "traces" / args.trace_filename)
    old_worker, old_write = launcher.runner.worker, launcher.write_json
    old_augment = experiment.augment

    def worker(config):
        # Same load order and native CSV reader as Task 2.9. Only replace the
        # trace argument that is hardcoded in the frozen worker.
        import cvxpy  # noqa: F401
        sys.path.insert(0, str(config.arena))
        import simulator
        cls = simulator.Simulator
        original = cls.__init__
        load = cls._load_trace

        def init(obj, *a, **kw):
            if kw.get("trace_type") != "philly":
                raise ValueError("Unexpected upstream trace selection")
            return original(obj, *a, **dict(kw, trace_type=trace))

        def checked_load(obj, *a, **kw):
            entries = load(obj, *a, **kw)
            if (obj.trace_type != trace or len(entries) != config.skip_rounds + config.rounds
                    or sum(map(len, entries[config.skip_rounds:])) != COUNTS[trace]):
                raise ValueError("Trace identity or bounds mismatch")
            return entries

        with patch.object(cls, "__init__", init), patch.object(cls, "_load_trace", checked_load):
            return old_worker(config)

    def actual_manifest(path, data):
        if path.name == "run.json":
            data["trace_sha256"] = trace_sha
        return old_write(path, data)

    def augment(engine, controller, policy):
        source = {"joint_retry": "joint_queue", "retry_only": "queue_only"}[policy]
        controller = old_augment(engine, controller, source)
        stream = stack.enter_context((args.out / "admissions.jsonl").open("x", encoding="utf-8"))
        retry.install_retry(engine, controller, stream)
        return controller

    with ExitStack() as stack:
        stack.enter_context(patch.object(launcher.runner, "worker", worker))
        stack.enter_context(patch.object(launcher, "write_json", actual_manifest))
        if args.policy == "share":
            return launcher.run(args)
        if args.policy in ("joint_retry", "retry_only"):
            stack.enter_context(patch.object(experiment, "augment", augment))
        experiment.execute(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", choices=tuple(TRACES))
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("--cpu", required=True, type=int, choices=(3, 6))
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--arena", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    execute(options(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
