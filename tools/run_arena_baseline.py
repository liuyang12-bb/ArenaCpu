"""Run the official simulator in a subprocess without changing the checkout."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ARENA = ROOT / "repos" / "arena"
RESULTS = ROOT / "results" / "arena_baseline"
CONFIG = RESULTS / "philly_config.json"


def git(arena, *args):
    return subprocess.check_output(["git", *args], cwd=arena, text=True).strip()


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=config["policies"])
    parser.add_argument("--rounds", type=int, default=config["max_sched_round"])
    parser.add_argument("--label", default="", help="Append a label to a repeat run")
    parser.add_argument("--arena", type=Path, default=ARENA, help="Pinned, pristine official checkout")
    parser.add_argument("--run-dir", type=Path, help="Explicit new output directory")
    parser.add_argument("--observe", choices=("reference", "full"), help="Task 2.7 read-only post-round observer")
    args = parser.parse_args()
    if args.rounds <= 0 or not all(c.isascii() and (c.isalnum() or c in "_-") for c in args.label):
        parser.error("Use positive rounds and a label containing only ASCII letters, digits, _ or -")
    arena = args.arena.resolve()
    commit = git(arena, "rev-parse", "HEAD")
    if commit != config["expected_commit"] or git(arena, "status", "--porcelain"):
        parser.error("The expected clean Arena checkout is required for this reproduction")

    name = f"philly_{args.rounds}_{args.policy}" + (f"_{args.label}" if args.label else "")
    run = (args.run_dir or RESULTS / name).resolve()
    run.mkdir()
    # Preload CVXPY on Windows before Arena imports pandas. The reverse order
    # crashes in OSQP's native initialization on the tested Windows setup.
    bootstrap = (
        "import cvxpy, runpy, sys; "
        "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__'); "
        "print('GPU runtime modules loaded:', sorted(set(m.split('.')[0] for m in sys.modules) "
        "& {'alpa', 'cupy', 'jax', 'jaxlib', 'ray', 'torch'}))"
    )
    observer = []
    if args.observe:
        bootstrap = bootstrap.replace("runpy.run_path(sys.argv[0]", "runpy.run_path(sys.argv.pop(0)")
        observer = [str(ROOT / "tools/task2_7_observer.py")]
    launch = ["-c", bootstrap] if (os.name == "nt" or observer) else []
    command = [sys.executable, "-B", "-u", "-X", "faulthandler", *launch, *observer, "simulator.py", f"--policy={args.policy}",
               f"--trace_type={config['trace_type']}", f"--max_sched_round={args.rounds}",
               *config["policies"][args.policy], f"--result_dir={run / 'metrics'}"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRIUS_")}
    overrides = {"CUDA_VISIBLE_DEVICES": "-1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(ROOT / ".matplotlib"),
                 "PYTHONHASHSEED": "0", "PYTHONNOUSERSITE": "1", "PYTHONPATH": ""}
    env.update(overrides)
    if args.observe:
        observation_env = {"ARENA_TASK27_OBSERVER": args.observe, "ARENA_TASK27_OUTPUT": str(run)}
        env.update(observation_env)
        overrides.update(observation_env)
    # Record the identity of the actual inputs without copying official datasets.
    inputs = {}
    for key, relative in {**{key: config[key] for key in ("trace_file", "cluster_file", "database_file")},
                          "dp_memory_file": "database/dp_mem.json",
                          "hardware_specs_file": "resources/hardware_specs.py"}.items():
        p = arena / relative
        inputs[key] = {"path": relative, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    metadata = {"command": command, "working_directory": str(arena), "policy": args.policy,
                "rounds_requested": args.rounds, "commit": commit, "inputs": inputs, "environment": overrides,
                "python_executable": sys.executable, "launcher_pid": os.getpid(),
                "python_version": sys.version, "start_utc": datetime.now(timezone.utc).isoformat()}
    if args.observe:
        metadata["observer"] = {"mode": args.observe, "script_sha256": hashlib.sha256(Path(observer[0]).read_bytes()).hexdigest()}
    manifest = run / "run.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    start = time.perf_counter()
    print(f"Running simulator. Logs and metrics: {run}", flush=True)
    try:
        with (run / "stdout.log").open("wb") as stdout, (run / "stderr.log").open("wb") as stderr:
            with subprocess.Popen(command, cwd=arena, env=env, stdout=stdout, stderr=stderr) as child:
                metadata["simulator_pid"] = child.pid
                manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                code = child.wait()
        metadata["exit_code"] = code
    finally:
        metadata.update(wall_seconds=round(time.perf_counter() - start, 3),
                        end_utc=datetime.now(timezone.utc).isoformat())
        manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
