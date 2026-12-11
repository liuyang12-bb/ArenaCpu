"""Prepare, execute and resume sequential, randomized CPU benchmark runs."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from .affinity import bind, select_cpus
from .loader import Loader
from .metrics import Sampler
from .system_info import machine_info
from benchmark.gpt.benchmark import configurations as gpt_configs
from benchmark.wide_resnet.benchmark import configurations as image_configs

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "cpu_benchmark"
RESULTS = ROOT / "results" / "cpu_benchmark"
ENV = {"CUDA_VISIBLE_DEVICES": "-1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
       "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1",
       "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def cohort(config):
    """Put an interpretable set of anchors first, then fill out the factorial grid."""
    cpu, w, b, p, seq = (config[k] for k in ("cpu_cores", "num_workers", "batch_size", "prefetch_factor", "sequence_length"))
    if config["workload"] == "wide_resnet":
        return ((b == 64 and w in {0, 2} and p in {None, 2}) or
                (cpu == 4 and ((b == 64 and p in {None, 2}) or (w == 2 and p == 2) or
                               (b == 64 and w in {2, 8} and p == 4))))
    return (seq == 512 and (w == 2 or cpu == 4)) or (seq == 1024 and cpu == 4 and w == 2)


def configs(host):
    groups = host["physical_cpu_groups"]
    wanted = [(n, "physical") for n in (1, 2, 4, 6, 8)] + [(n, "logical") for n in (12, 16)]
    affinities = [(n, kind) for n, kind in wanted if n <= (len(groups) if kind == "physical" else sum(map(len, groups)))]
    for cfg in [*image_configs(affinities), *gpt_configs(affinities)]:
        yield {**cfg, "cpu_affinity": select_cpus(groups, cfg["cpu_cores"], cfg["affinity_kind"]),
               "cohort": "anchor" if cohort(cfg) else "factorial"}


def make_plan(args):
    host = machine_info()
    items = list(configs(host))
    if args.profile == "smoke":
        items = [x for x in items if x["cpu_cores"] == 2 and x["num_workers"] in (0, 2) and
                 ((x["workload"] == "wide_resnet" and x["batch_size"] == 32 and x["prefetch_factor"] in (None, 2))
                  or x["sequence_length"] == 512)]
    repeats = args.repeats if args.repeats is not None else (1 if args.profile == "smoke" else 5)
    if repeats < (1 if args.profile == "smoke" else 5) or min(args.warmup, args.measurement) <= 0:
        raise ValueError("Use at least five replicates in a formal plan and positive windows")
    data = args.data.resolve()
    manifests = {name: read_json(data / ("wide_resnet" if name == "wide_resnet" else "gpt") / "manifest.json")
                 for name in ("wide_resnet", "gpt")}
    for m in manifests.values():
        m.pop("jpeg_files", None)
    sources = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
               for p in sorted((ROOT / "benchmark").rglob("*.py")) if "tests" not in p.parts}
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT)
    impl_commit = git.stdout.strip() if git.returncode == 0 else None
    order = random.Random(args.order_seed)
    entries = []
    for tier in ("anchor", "factorial"):
        subset = [item for item in items if item["cohort"] == tier]
        for repeat in range(1, repeats + 1):
            order.shuffle(subset)
            for item in subset:
                scope = [item[k] for k in ("scenario", "affinity_kind", "cpu_cores", "num_workers", "batch_size",
                                           "sequence_length", "prefetch_factor")]
                config_id = "-".join(str(x) if x is not None else "na" for x in scope)
                entries.append({**item, "config_id": config_id, "replicate": repeat, "order_index": len(entries) + 1,
                                "random_seed": args.seed, "run_id": f"{config_id}-r{repeat}",
                                "warmup_seconds": args.warmup, "measurement_seconds": args.measurement,
                                "min_wrn_images": args.min_images, "min_gpt_tokens": args.min_tokens})
    try:
        input_path = data.relative_to(ROOT).as_posix()
    except ValueError:
        input_path = str(data)
    return {"schema_version": 1, "profile": args.profile, "created_utc": now(), "data_dir": input_path,
            "implementation_commit": impl_commit, "source_sha256": sources, "random_order_seed": args.order_seed,
            "planned_configs": len(items), "planned_runs": len(entries), "replicates": repeats,
            "host": host, "datasets": manifests, "environment": ENV,
            "cache_mode": "OS-file-cache warmed by repeated opens and per-run warm-up; not cold storage", "runs": entries}


def run_one(plan, cfg):
    for key, value in plan["environment"].items():
        os.environ[key] = value
    cpu_ids = bind(cfg["cpu_affinity"])
    data = ROOT / plan["data_dir"]
    host = plan["host"]
    ds = plan["datasets"][cfg["workload"]]
    image = cfg["workload"] == "wide_resnet"
    out_tokens = 0 if image else cfg["sequence_length"] * cfg["batch_size"]
    minimum = math.ceil(cfg["min_wrn_images"] / cfg["batch_size"] if image else cfg["min_gpt_tokens"] / out_tokens)
    launched = time.perf_counter()
    timestamp = now()
    with Loader(cfg, data, cpu_ids) as loader:
        setup_seconds = time.perf_counter() - launched
        warm = loader.phase(0, cfg["warmup_seconds"], 2)
        sampler = Sampler(loader.pids)
        sampler.begin()
        try:
            measured = loader.phase(0, cfg["measurement_seconds"], minimum)
        finally:
            sampler.stop.set()
            sampler.thread.join()
        elapsed = measured["wall_time_seconds"]
        metrics = sampler.end(elapsed, len(cpu_ids))
        samples = measured["batches"] * cfg["batch_size"]
        tokens = measured["batches"] * out_tokens
        record = {**cfg, **measured, **metrics, "processed_samples": samples, "processed_tokens": tokens,
                  "samples_per_second": samples / elapsed, "tokens_per_second": tokens / elapsed if tokens else None,
                  "sequences_per_second": samples / elapsed if tokens else None,
                  "cpu_seconds_per_sample": metrics["cpu_seconds"] / samples,
                  "cpu_seconds_per_token": metrics["cpu_seconds"] / tokens if tokens else None,
                  "dataset": ds["dataset"], "dataset_version": ds["dataset_version"], "dataset_sha256": ds["source_sha256"],
                  "tokenizer": ds.get("tokenizer"), "host_memory_total_bytes": host["host_memory_total_bytes"],
                  "physical_cores": host["physical_cores"], "logical_threads": host["logical_threads"],
                  "cpu_model": host["cpu_model"], "software_versions": host["software_versions"], "os": host["os"],
                  "timestamp": timestamp, "actual_cpu_affinity": cpu_ids, "worker_cpu_affinities": loader.worker_affinities,
                  "profile": plan["profile"], "implementation_commit": plan["implementation_commit"],
                  "warmup_actual_seconds": warm["wall_time_seconds"], "warmup_batches": warm["batches"],
                  "startup_seconds": setup_seconds, "prefetch_shared_buffer_mb": loader.buffer_bytes / 1_000_000 if cfg["num_workers"] else 0.,
                  "measurement_batch_start": 0, "memory_samples": sampler.samples}
    record["total_trial_seconds"] = time.perf_counter() - launched
    return record


def append(path, value):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(line(value) + "\n")


def execute(args):
    planfile = args.plan.resolve()
    plan = read_json(planfile)
    out = planfile.parent
    for relative, expected in plan["source_sha256"].items():
        if sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Benchmark source changed since this plan was created: {relative}")
    results = RESULTS if plan["profile"] == "formal" and out == RESULTS else out
    completed = set()
    for workload in ("wide_resnet", "gpt"):
        (results / workload).mkdir(parents=True, exist_ok=True)
        path = results / workload / "trials.jsonl"
        if path.exists():
            completed.update(json.loads(row)["run_id"] for row in path.read_text(encoding="utf-8").splitlines())
    count, failures = 0, 0
    started = time.monotonic()
    lock = out / ".running"
    with lock.open("x", encoding="ascii") as f:
        f.write(str(os.getpid()))
    try:
        for item in plan["runs"]:
            if item["run_id"] in completed or (args.cohort and args.cohort != item["cohort"]):
                continue
            if (args.limit and count >= args.limit) or (args.budget and time.monotonic() - started >= args.budget):
                break
            count += 1
            call = [sys.executable, "-B", "-m", "benchmark.common.runner", "one", str(planfile), str(item["order_index"])]
            result = subprocess.run(call, cwd=ROOT, env={**os.environ, **ENV}, capture_output=True, text=True, encoding="utf-8")
            event = {"run_id": item["run_id"], "order_index": item["order_index"], "completed_utc": now(),
                     "exit_code": result.returncode, "stderr": result.stderr}
            if result.returncode == 0:
                try:
                    record = json.loads(result.stdout)
                    if record["run_id"] != item["run_id"]:
                        raise ValueError("Wrong result for run ID")
                    append(results / item["workload"] / "trials.jsonl", record)
                    completed.add(item["run_id"])
                except (ValueError, KeyError) as error:
                    event.update(exit_code=1, validation_error=str(error), stdout=result.stdout)
            else:
                event["stdout"] = result.stdout
            append(out / "events.jsonl", event)
            failures += bool(event["exit_code"])
            if count % 5 == 1 or event["exit_code"]:
                print(f"[{now()}] {len(completed)}/{plan['planned_runs']} completed, {failures} failed this session, {item['run_id']}", flush=True)
            if failures >= 3:
                raise RuntimeError("Three trials failed. Inspect events.jsonl before resuming.")
    finally:
        lock.unlink(missing_ok=True)
    print(f"{len(completed)}/{plan['planned_runs']} completed, {failures} failed this session", flush=True)
    return int(bool(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Create an immutable randomized schedule")
    plan.add_argument("output", type=Path)
    plan.add_argument("--profile", choices=("formal", "smoke"), default="formal")
    plan.add_argument("--data", type=Path, default=DATA)
    plan.add_argument("--seed", type=int, default=20261211)
    plan.add_argument("--order-seed", type=int, default=41591)
    plan.add_argument("--warmup", type=float, default=0.75)
    plan.add_argument("--measurement", type=float, default=1.5)
    plan.add_argument("--min-images", type=int, default=512)
    plan.add_argument("--min-tokens", type=int, default=16384)
    plan.add_argument("--repeats", type=int)
    run = sub.add_parser("run", help="Run sequentially or resume using saved successful run IDs")
    run.add_argument("plan", type=Path)
    run.add_argument("--cohort", choices=("anchor", "factorial"))
    run.add_argument("--limit", type=int)
    run.add_argument("--budget", type=float, help="Finish the current trial and exit after this many seconds")
    one = sub.add_parser("one", help=argparse.SUPPRESS)
    one.add_argument("plan", type=Path)
    one.add_argument("index", type=int)
    args = p.parse_args()
    if args.command == "plan":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        value = make_plan(args)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(f"{value['planned_configs']} configurations and {value['planned_runs']} runs")
    elif args.command == "run":
        return execute(args)
    else:
        plan = read_json(args.plan)
        print(line(run_one(plan, plan["runs"][args.index - 1])))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
