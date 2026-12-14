"""Measure CPU-only co-located JPEG loaders and their prefetch buffers."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import csv
import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import random
import subprocess
import sys
from threading import Barrier
import time

from task2_7_jpeg import (
    EXPECTED_SHA, RAW, SOURCE, Sampler, append, bind, init_worker, jsonl, machine_info, mean_ci,
    np, phase, psutil, select_cpus, utc,
)
from task2_8_prepare import ROOT, digest, read_json, write_json

RESULT = ROOT / "results/task2_8/cpu"
SEED = 202612138
BATCH = 128
WORKERS = 2
SHAPE = (BATCH, 224, 224, 3)
BUFFER_BYTES = int(np.prod(SHAPE)) * np.dtype(np.float32).itemsize
QUEUE_BUDGET_BYTES = 256 * 1024**2
CONFIGS = {
    "solo_2c_pf2": (2, 1, 2, False),
    "pair_2c_pf2": (2, 2, 2, False),
    "pair_4c_pf2": (4, 2, 2, False),
    "pair_4c_split_pf2": (4, 2, 2, True),
    "pair_4c_pf1": (4, 2, 1, False),
}
COMPARISONS = (
    ("same_2_cores_first_loader", "pair_2c_pf2", "solo_2c_pf2", "first_loader_images_per_s"),
    ("same_2_cores_aggregate", "pair_2c_pf2", "solo_2c_pf2", "aggregate_images_per_s"),
    ("grow_shared_from_2_to_4_cores", "pair_4c_pf2", "pair_2c_pf2", "aggregate_images_per_s"),
    ("split_same_4_cores", "pair_4c_split_pf2", "pair_4c_pf2", "aggregate_images_per_s"),
    ("reduce_prefetch_under_ring_budget", "pair_4c_pf1", "pair_4c_pf2", "aggregate_images_per_s"),
)


def make_plan(out):
    dataset = read_json(RAW / "dataset.json")
    inventory = RAW / "jpeg_inventory.csv"
    if dataset["sha256"] != EXPECTED_SHA or dataset["inventory_sha256"] != digest(inventory):
        raise ValueError("Expected the verified Task 2.7 full-size Imagenette dataset")
    with inventory.open(newline="", encoding="utf-8") as stream:
        checksums = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream) if r["split"] == "train"}
    paths = sorted(checksums)
    rng = random.Random(SEED)
    rng.shuffle(paths)
    subsets = [paths[:1024], paths[1024:2048]]
    for name in subsets[0] + subsets[1]:
        if digest(SOURCE / name) != checksums[name]:
            raise ValueError(f"JPEG checksum mismatch for {name}")

    host = machine_info()
    runs = []
    for block in (1, 2, 3):
        order = list(CONFIGS)
        rng.shuffle(order)
        for name in order:
            cores, loaders, prefetch, split = CONFIGS[name]
            cpus = select_cpus(host["physical_cpu_groups"], cores, "physical")
            affinities = [cpus[:2], cpus[2:]] if split else [cpus] * loaders
            runs.append({"id": f"{name}-r{block}", "block": block, "config": name, "physical_cores": cores,
                         "parent_affinity": cpus, "loader_affinities": affinities, "prefetch": prefetch})
    plan = {"dataset_sha256": EXPECTED_SHA, "inventory_sha256": digest(inventory), "subsets": subsets, "seed": SEED,
            "host": host, "batch_images_per_queue_slot": BATCH, "workers_per_loader": WORKERS,
            "warmup_seconds": 12, "measurement_seconds": 30,
            "queue_budget_bytes": QUEUE_BUDGET_BYTES, "script_sha256": digest(Path(__file__)),
            "shared_pipeline_sha256": digest(Path(__file__).with_name("task2_7_jpeg.py")), "runs": runs}
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists():
        raise FileExistsError("The output already has a benchmark plan")
    write_json(out / "plan.json", plan)


def measure(plan, entry, smoke=False):
    parent_aff = bind(entry["parent_affinity"])
    loader_aff = entry["loader_affinities"]
    pf = entry["prefetch"]
    reserved = len(loader_aff) * pf * BUFFER_BYTES
    # The comparison changes the application's buffer budget. Avoid memory
    # pressure on this machine from running the benchmark itself.
    if psutil.virtual_memory().available < reserved + 480 * 1024**2:
        raise MemoryError("Host has insufficient free RAM for this trial's bounded buffers and process overhead")
    context = mp.get_context("spawn")
    start = utc()
    with ExitStack() as resources:
        # Exit the thread pool before releasing the underlying process pools.
        pools = []
        for affinity, files in zip(loader_aff, plan["subsets"][:len(loader_aff)], strict=True):
            shm = SharedMemory(create=True, size=pf * BUFFER_BYTES)
            resources.callback(shm.unlink)
            resources.callback(shm.close)
            output = np.ndarray((pf, *SHAPE), dtype=np.float32, buffer=shm.buf)
            status = context.Queue()
            resources.callback(status.close)
            pool = resources.enter_context(ProcessPoolExecutor(
                max_workers=WORKERS, mp_context=context, initializer=init_worker,
                initargs=(shm.name, BATCH, pf, affinity, [str(SOURCE / x) for x in files], status),
            ))
            pools.append((pool, output, status))
        threads = resources.enter_context(ThreadPoolExecutor(max_workers=len(pools)))
        params = {"batch": BATCH, "prefetch": pf}

        def run_phases(seconds, start_sampler=None):
            jobs = [threads.submit(phase, pool, output, params, seconds, start_sampler=start_sampler)
                    for pool, output, _ in pools]
            return [job.result() for job in jobs]

        warm = run_phases(2 if smoke else plan["warmup_seconds"])
        workers = [sorted(status.get(timeout=20) for _ in range(WORKERS)) for _, _, status in pools]
        if any(len({pid for pid, _ in group}) != WORKERS or any(actual != expected for _, actual in group)
               for expected, group in zip(loader_aff, workers, strict=True)):
            raise ValueError("Unexpected loader worker count or CPU affinity")
        sampler = Sampler([os.getpid(), *[pid for group in workers for pid, _ in group]], interval=0.5)
        barrier = Barrier(len(pools), action=sampler.begin, timeout=30)
        phases = run_phases(4 if smoke else plan["measurement_seconds"], barrier.wait)
        elapsed = time.perf_counter() - sampler.start
        stats = sampler.end(elapsed, len(parent_aff))
    count = sum(row["processed_images"] for row in phases)
    rates = [row["processed_images"] / row["wall_seconds"] for row in phases]
    return {**entry, **stats, "started_utc": start, "evidence": "local_CPU_only_JPEG",
            "wall_seconds": elapsed, "parent_affinity_verified": parent_aff, "workers_verified": workers,
            "warmup": warm, "per_loader": phases, "loader_images_per_s": rates,
            "first_loader_images_per_s": rates[0], "aggregate_images_per_s": count / elapsed,
            "cpu_seconds_per_image": stats["cpu_seconds"] / count, "processed_images": count,
            "distinct_nominal_queue_bytes": reserved, "fits_256_mib_queue_budget": reserved <= QUEUE_BUDGET_BYTES,
            "memory_samples": sampler.samples}


def run(out):
    plan = read_json(out / "plan.json")
    if (plan["script_sha256"] != digest(Path(__file__))
            or plan["shared_pipeline_sha256"] != digest(Path(__file__).with_name("task2_7_jpeg.py"))):
        raise ValueError("Benchmark code changed after plan creation")
    completed = {r["id"] for r in jsonl(out / "trials.jsonl")}
    for entry in plan["runs"]:
        if entry["id"] in completed:
            continue
        env = {**os.environ, **{key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
        argv = [sys.executable, "-B", str(Path(__file__).resolve()), "one", "--out", str(out.resolve()), "--trial", entry["id"]]
        start = utc()
        proc = subprocess.run(argv, capture_output=True, encoding="utf-8", env=env, check=False)
        append(out / "run_log.jsonl", {"id": entry["id"], "start_utc": start, "end_utc": utc(),
                                      "exit_code": proc.returncode, "stderr": proc.stderr})
        if proc.returncode != 0:
            raise RuntimeError(f"{entry['id']} failed: {proc.stderr}")
        row = json.loads(proc.stdout)
        if (row["wall_seconds"] < plan["measurement_seconds"] or row["cpu_seconds"] <= 0
                or any(b["wall_seconds"] < plan["measurement_seconds"] or b["processed_images"] <= 0 for b in row["per_loader"])
                or any(b["wall_seconds"] < plan["warmup_seconds"] for b in row["warmup"])):
            raise ValueError(f"Incomplete measurement {entry['id']}")
        append(out / "trials.jsonl", row)
        print(f"{row['id']}  {row['aggregate_images_per_s']:.1f} images/s", flush=True)


def summarize(out):
    plan = read_json(out / "plan.json")
    expected = {row["id"]: row for row in plan["runs"]}
    groups, seen = defaultdict(dict), set()
    for row in jsonl(out / "trials.jsonl"):
        trial_id = row["id"]
        if trial_id in seen or any(row.get(k) != v for k, v in expected[trial_id].items()):
            raise ValueError(f"Unexpected trial {trial_id}")
        seen.add(trial_id)
        groups[row["config"]][row["block"]] = row
    if seen != set(expected):
        raise ValueError("Incomplete benchmark plan")
    measures = ("aggregate_images_per_s", "first_loader_images_per_s", "cpu_seconds_per_image",
                "host_other_cpu_cores_avg", "peak_memory_mb", "peak_private_commit_mb", "end_tree_uss_mb")
    rows = {}
    for name, trials in groups.items():
        ordered = list(trials.values())
        rows[name] = {**{k: mean_ci([r[k] for r in ordered]) for k in measures},
                      "distinct_nominal_queue_bytes": ordered[0]["distinct_nominal_queue_bytes"],
                      "fits_256_mib_queue_budget": ordered[0]["fits_256_mib_queue_budget"],
                      "min_available_system_mb_across_trials": min(r["min_host_available_mb"] for r in ordered)}
    effects = {}
    for name, compared, base, metric in COMPARISONS:
        paired = [100 * (groups[compared][b][metric] / groups[base][b][metric] - 1) for b in sorted(groups[base])]
        effects[name] = {"paired_change_pct": mean_ci(paired), "block_changes_pct": paired}
    write_json(out / "summary.json", {"completed_trials": len(seen), "configs": rows, "paired_effects": effects})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "summarize", "one", "smoke"))
    parser.add_argument("--out", type=Path, default=RESULT)
    parser.add_argument("--trial")
    args = parser.parse_args()
    if args.command == "plan":
        make_plan(args.out)
    elif args.command == "run":
        run(args.out)
    elif args.command == "summarize":
        summarize(args.out)
    else:
        plan = read_json(args.out / "plan.json")
        trial = args.trial or "pair_4c_pf2-r1"
        row = next(r for r in plan["runs"] if r["id"] == trial)
        print(json.dumps(measure(plan, row, args.command == "smoke"), allow_nan=False))


if __name__ == "__main__":
    main()
