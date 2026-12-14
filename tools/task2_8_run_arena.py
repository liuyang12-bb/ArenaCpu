"""Run an Arena policy on Task 2.8 input fixtures and observe its placement."""

import argparse
from datetime import datetime, timezone
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from task2_8_prepare import ARENA, DATA, GPU_LAYOUT, ROOT, TRACE, VARIANT, digest, read_json, require_checkout, write_json

RESULTS = ROOT / "results/task2_8"
OFFICIAL_DB = "database/prof_database.pkl"
DB_SHA256 = "1fa77d5df09f0d4201d496fd7ced21e28ca9e93bfa0dfa246bd07a0ddf4e3e88"


def load_scenario(arena, inputs, scenario):
    experiment = read_json(DATA / "experiment.json")
    catalog = read_json(inputs / "synergy_profiles.json")
    manifest = read_json(inputs / "trace_manifest.json")
    trace = arena / TRACE if scenario == "original" else inputs / "traces" / scenario / TRACE.name
    if (digest(trace) != manifest["scenarios"][scenario]["trace_sha256"]
            or digest(arena / TRACE) != manifest["source_trace_sha256"]
            or digest(arena / OFFICIAL_DB) != DB_SHA256
            or catalog["source_commit"] != experiment["synergy_commit"]):
        raise ValueError("Unexpected trace, database, or external profile version")
    profiles = catalog["profiles"] if scenario != "original" else {}
    return trace, profiles


def add_profile_inputs(sim, profiles):
    from resources.hardware_specs import supported_model_cfgs

    optimal = sim.scheduler.db_querier.prof_db["optimal"]
    labels = {}
    for family, profile in profiles.items():
        batch = profile["batch_images"]
        seconds = profile["reference_iteration_seconds"]
        key = f"{family}_{VARIANT}_{batch}"
        if (key in optimal or family in supported_model_cfgs or profile["layout"] != GPU_LAYOUT
                or profile["arena_model_name"] != f"{family}__{VARIANT}" or not 0 < seconds <= 300):
            raise ValueError(f"Unexpected injected profile {family}")
        # With one size and only one V100 GPU layout, Arena's existing fallback
        # has no alternate layout/size entry for unsupported small-job queries.
        supported_model_cfgs[family] = {"param_num": [VARIANT], "batch_size": [batch]}
        optimal[key] = {GPU_LAYOUT: seconds}
        labels[key] = "external_synergy_resource_rich_reference"
    return labels


def worker(arena, inputs, scenario, policy, rounds, out, observe):
    # The official runner uses the same preload to avoid a native OSQP import issue on Windows.
    import cvxpy  # noqa: F401

    sys.path.insert(0, str(arena))
    import simulator
    from macro.macro_def import ITER_NUM_SCALE_FACTOR_SIM, SCHEDULING_INTERVAL

    expected = read_json(DATA / "experiment.json")
    if (SCHEDULING_INTERVAL != expected["round_seconds"]
            or ITER_NUM_SCALE_FACTOR_SIM != expected["arena_trace_iterations_per_simulated_iteration"]):
        raise ValueError("Arena timing constants do not match the experiment")
    trace, profiles = load_scenario(arena, inputs, scenario)
    sim = simulator.Simulator(policy=policy, trace_type="philly", enable_alpa=True, sched_with_opt=True)
    sim.trace_manager.trace_dir = str(trace.parent)
    labels = add_profile_inputs(sim, profiles)
    if observe:
        from task2_7_observer import install

        with (gzip.open(out / "round_state.jsonl.gz", "wt", encoding="utf-8") as log,
              gzip.open(out / "state_proofs.jsonl.gz", "wt", encoding="utf-8") as proofs):
            install(simulator, out, "full", log, proofs, profile_sources=labels)
            sim.simulate(result_dir=str(out / "metrics"), max_sched_round=rounds)
    else:
        sim.simulate(result_dir=str(out / "metrics"), max_sched_round=rounds)
    runtime = sorted(set(k.partition(".")[0] for k in sys.modules) & {"alpa", "cupy", "jax", "jaxlib", "ray", "torch"})
    print(f"GPU runtime modules loaded: {runtime}")
    if runtime:
        raise RuntimeError("This experiment requires the CPU-only simulator")


def main():
    config = read_json(DATA / "experiment.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=config["scenarios"])
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--inputs", type=Path, default=DATA)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--policy", choices=("crius", "fcfs"), default="crius")
    parser.add_argument("--rounds", type=int, default=config["rounds"])
    parser.add_argument("--without-observer", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.rounds <= config["rounds"]:
        parser.error("Rounds must be in the prepared trace window")
    arena, inputs = args.arena.resolve(), args.inputs.resolve()
    out = (args.out or RESULTS / args.policy / args.scenario).resolve()
    if args.worker:
        worker(arena, inputs, args.scenario, args.policy, args.rounds, out, not args.without_observer)
        return 0

    require_checkout(arena, config["arena_commit"])
    trace, profiles = load_scenario(arena, inputs, args.scenario)
    out.mkdir(parents=True)
    command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), args.scenario, "--worker",
               "--arena", str(arena), "--inputs", str(inputs), "--out", str(out), "--rounds", str(args.rounds),
               "--policy", args.policy]
    if args.without_observer:
        command.append("--without-observer")
    overrides = {"CUDA_VISIBLE_DEVICES": "-1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(ROOT / ".matplotlib"),
                 "PYTHONNOUSERSITE": "1", "PYTHONHASHSEED": "0", "PYTHONPATH": ""}
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRIUS_")}
    env.update(overrides)
    manifest = {"scenario": args.scenario, "rounds": args.rounds, "policy": args.policy,
                "simulator_options": {"enable_alpa": True, "sched_with_opt": True},
                "observer": not args.without_observer, "arena_commit": config["arena_commit"],
                "trace_sha256": digest(trace), "external_profiles_sha256": digest(inputs / "synergy_profiles.json"),
                "external_models": list(profiles), "official_db_sha256": DB_SHA256,
                "cluster_sha256": digest(arena / "resources/sim_cluster_spec.json"),
                "runner_sha256": digest(Path(__file__)), "observer_sha256": digest(Path(__file__).with_name("task2_7_observer.py")),
                "command": command, "working_directory": str(arena), "environment": overrides,
                "python_version": sys.version, "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "run.json", manifest)
    print(f"Arena {args.policy}/{args.scenario}: {args.rounds} rounds, logs in {out}", flush=True)
    start = perf_counter()
    with (out / "stdout.log").open("wb") as stdout, (out / "stderr.log").open("wb") as stderr:
        process = subprocess.run(command, cwd=arena, env=env, stdout=stdout, stderr=stderr, check=False)
    manifest.update(exit_code=process.returncode, wall_seconds=round(perf_counter() - start, 3),
                    ended_utc=datetime.now(timezone.utc).isoformat())
    if process.returncode == 0:
        path = out / "stdout.log"
        with path.open("rb") as src, gzip.open(out / "stdout.log.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        path.unlink()
    write_json(out / "run.json", manifest)
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
