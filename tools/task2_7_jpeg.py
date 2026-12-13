"""Run a separate full-size Imagenette benchmark with a bounded shared NHWC batch queue."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256, file_digest
from io import BytesIO
import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import psutil
from benchmark.analysis.aggregate import mean_ci, jsonl
from benchmark.common.affinity import bind, select_cpus
from benchmark.common.metrics import Sampler
from benchmark.common.system_info import machine_info
from benchmark.wide_resnet.transforms import decode, flip, normalize

OUT = ROOT / "data/cpu_benchmark/224x224"
RAW, PROC = OUT / "raw", OUT / "processed"
SOURCE = RAW / "source"
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"
EXPECTED_SHA = "6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd"
EXPECTED_SIZE = 1557161267
CHUNK = 32
NATIVE, ORDER = 20261211, 270261211
# (physical cores, workers, global benchmark batch, in-flight global batches)
PROFILES = [(1, 1, 256, 2), (2, 2, 256, 2), (4, 2, 256, 2), (8, 4, 256, 2),
            (8, 8, 256, 2), (8, 8, 256, 4), (8, 8, 512, 2)]


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append(path, value):
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare():
    archive = SOURCE / "imagenette2.tgz"
    if archive.stat().st_size != EXPECTED_SIZE or digest(archive) != EXPECTED_SHA:
        raise ValueError("The full-size official transfer failed the size/SHA-256 check")
    disk = shutil.disk_usage(OUT)
    if disk.free < 3 * 1024**3:
        raise OSError("Full-size extraction and logs require at least 3 GiB free")
    inventory = {}
    skipped = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            parts = name.parts
            if (not member.isfile() or len(parts) != 4 or parts[0] != "imagenette2" or
                    parts[1] not in {"train", "val"} or name.suffix.lower() not in {".jpeg", ".jpg"} or
                    any(p in {".", ".."} or "\\" in p or ":" in p for p in parts)):
                continue
            with tar.extractfile(member) as stream:
                content = stream.read()
            with Image.open(BytesIO(content)) as im:
                if im.format != "JPEG":
                    skipped.append({"file": name.as_posix(), "detected_format": im.format})
                    continue
                width, height = im.size
            rel = name.as_posix()
            if rel in inventory:
                raise ValueError(f"Duplicate archive member {rel}")
            if parts[1] == "train":
                local = SOURCE.joinpath(*parts)
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(content)
            inventory[rel] = {"relative_path": rel, "split": parts[1], "width": width, "height": height,
                              "file_bytes": len(content), "sha256": sha256(content).hexdigest()}
    counts = dict(Counter(r["split"] for r in inventory.values()))
    if counts != {"train": 9469, "val": 3925}:
        raise ValueError(f"Unexpected JPEG inventory {counts}, {skipped[:5]}")
    records = [inventory[k] for k in sorted(inventory)]
    with (RAW / "jpeg_inventory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    train = [r for r in records if r["split"] == "train"]
    train_paths = [r["relative_path"] for r in train]
    old = read(ROOT / "data/cpu_benchmark/wide_resnet/manifest.json")
    matched = set(PurePosixPath(p).name for p in old["jpeg_files"]) == {PurePosixPath(p).name for p in train_paths}
    fields = ("width", "height", "file_bytes")
    stats = {k: [float(v) for v in np.percentile([r[k] for r in train], [0, 10, 50, 90, 99, 100])] for k in fields}
    short = [min(r["width"], r["height"]) for r in train]
    stats["short_edge"] = [float(v) for v in np.percentile(short, [0, 10, 50, 90, 99, 100])]
    manifest = {"evidence": "derived", "dataset": "fast.ai full-size Imagenette v2", "url": URL,
                "sha256": EXPECTED_SHA, "archive_bytes": EXPECTED_SIZE, "disk_free_before_extract": disk.free,
                "count": counts, "skipped_non_jpeg": skipped, "train_total_bytes": sum(r["file_bytes"] for r in train),
                "percentile_order": [0, 10, 50, 90, 99, 100], "train_percentiles": stats,
                "train_min_edge_under_256": sum(x < 256 for x in short), "same_train_filenames_as_160": matched,
                "inventory_sha256": digest(RAW / "jpeg_inventory.csv"), "train_paths": train_paths}
    dump(RAW / "dataset.json", manifest)
    print(f"Verified full-size dataset and indexed {counts}", flush=True)


def plan():
    if (RAW / "plan.json").exists():
        raise FileExistsError("The recorded plan is immutable")
    data = read(RAW / "dataset.json")
    host = machine_info()
    rng, runs = random.Random(ORDER), []
    for replicate in range(1, 6):
        candidates = list(PROFILES)
        rng.shuffle(candidates)
        for c, w, b, p in candidates:
            cid = f"c{c}-w{w}-b{b}-pf{p}"
            runs.append({"config_id": cid, "run_id": f"{cid}-r{replicate}", "replicate": replicate,
                         "order": len(runs), "cores": c, "workers": w, "batch": b, "prefetch": p,
                         "cpu_affinity": select_cpus(host["physical_cpu_groups"], c, "physical")})
    dump(RAW / "plan.json", {"dataset_sha256": data["sha256"], "dataset_manifest_sha256": digest(RAW / "dataset.json"),
         "host": host, "seed": NATIVE, "order_seed": ORDER, "warmup_seconds": 30, "measurement_seconds": 60,
         "cache_protocol": "warm-cache; pre-read all train files once, 30 s per-trial preheat, same stable file order",
         "layout": "NHWC float32 RGB", "resize_short_edge": 256, "crop": 224, "chunk_images": CHUNK,
         "cpu_source_sha256_at_plan": digest(Path(__file__)), "runs": runs})
    print(f"Created {len(runs)} planned trials", flush=True)


def init_worker(name, batch, prefetch, cpus, files, status):
    global WORKER_MEMORY, OUTPUT, FILES
    actual = bind(cpus)
    WORKER_MEMORY = SharedMemory(name=name)
    OUTPUT = np.ndarray((prefetch, batch, 224, 224, 3), np.float32, buffer=WORKER_MEMORY.buf)
    FILES = files
    status.put((os.getpid(), actual))


def process_chunk(slot, batch_index, batch, begin):
    stages = Counter()
    clock = time.perf_counter_ns
    for local in range(begin, min(begin + CHUNK, batch)):
        i = batch_index * batch + local
        rng = random.Random(NATIVE + i * 1_000_003)
        t = clock()
        jpeg = Path(FILES[i % len(FILES)]).read_bytes()
        stages["file_read"] += clock() - t
        t = clock()
        im = decode(jpeg)
        stages["jpeg_decode"] += clock() - t
        t = clock()
        scale = 256 / min(im.size)
        im = im.resize(tuple(round(x * scale) for x in im.size), Image.Resampling.BILINEAR)
        stages["resize"] += clock() - t
        t = clock()
        x, y = rng.randrange(im.width - 223), rng.randrange(im.height - 223)
        im = im.crop((x, y, x + 224, y + 224))
        stages["random_crop"] += clock() - t
        t = clock()
        im = flip(im, rng)
        stages["random_flip"] += clock() - t
        t = clock()
        tensor = normalize(im)
        stages["normalize_and_to_float32"] += clock() - t
        t = clock()
        np.copyto(OUTPUT[slot, local], tensor)
        stages["batch_assembly_write"] += clock() - t
    return stages


def phase(pool, output, entry, seconds, *, start_sampler=None):
    clock = time.perf_counter
    batch, pf = entry["batch"], entry["prefetch"]
    queue, stages = deque(), Counter()
    start, batches, checksum = clock(), 0, 0.

    def submit(slot, index):
        futures = [pool.submit(process_chunk, slot, index, batch, i) for i in range(0, batch, CHUNK)]
        queue.append((slot, futures))

    if start_sampler:
        start_sampler()
        start = clock()
    for slot in range(pf):
        submit(slot, slot)
    while queue:
        slot, group = queue.popleft()
        for future in group:
            stages.update(future.result(timeout=180))
        t = time.perf_counter_ns()
        checksum += float(output[slot, 0, 0, 0, 0]) + float(output[slot, -1, -1, -1, -1])
        stages["batch_consume"] += time.perf_counter_ns() - t
        batches += 1
        if clock() - start < seconds:
            submit(slot, batches + len(queue))
    elapsed = clock() - start
    return {"batches": batches, "processed_images": batches * batch, "wall_seconds": elapsed,
            "output_checksum": checksum, "stage_wall_seconds": {k: v / 1e9 for k, v in sorted(stages.items())}}


def trial(entry, requested, smoke=False):
    data = read(RAW / "dataset.json")
    cpus = bind(entry["cpu_affinity"])
    paths = data["train_paths"]
    random.Random(NATIVE).shuffle(paths)
    files = [str(SOURCE / p) for p in paths]
    shape = (entry["prefetch"], entry["batch"], 224, 224, 3)
    size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
    status = mp.get_context("spawn").Queue()
    warm_seconds = 1 if smoke else requested["warmup_seconds"]
    measure_seconds = 2 if smoke else requested["measurement_seconds"]
    shm = SharedMemory(create=True, size=size)
    try:
        out = np.ndarray(shape, np.float32, buffer=shm.buf)
        with ProcessPoolExecutor(max_workers=entry["workers"], mp_context=mp.get_context("spawn"),
                                 initializer=init_worker,
                                 initargs=(shm.name, entry["batch"], entry["prefetch"], cpus, files, status)) as pool:
            warm = phase(pool, out, entry, warm_seconds)
            workers = dict(status.get(timeout=30) for _ in range(entry["workers"]))
            if len(workers) != entry["workers"] or any(v != cpus for v in workers.values()):
                raise ValueError("Worker process or affinity verification failed")
            # PID order is explicit and stable within the trial output.
            pids = [os.getpid(), *sorted(workers)]
            sampler = Sampler(pids)
            stamp = utc()
            got = phase(pool, out, entry, measure_seconds, start_sampler=sampler.begin)
            stat = sampler.end(got["wall_seconds"], len(cpus))
        n = got["processed_images"]
        return {**entry, **got, **stat, "start_utc": stamp, "evidence": "measured",
                "cache_mode": "warm", "pids": pids, "verified_affinities": [cpus, *[workers[i] for i in pids[1:]]],
                "warmup_actual_seconds": warm["wall_seconds"], "warmup_images": warm["processed_images"],
                "images_per_second": n/got["wall_seconds"], "cpu_seconds_per_image": stat["cpu_seconds"]/n,
                "batch_buffer_bytes": size, "memory_samples": sampler.samples}
    finally:
        shm.close()
        shm.unlink()
        status.close()


def run():
    p = read(RAW / "plan.json")
    if p["dataset_manifest_sha256"] != digest(RAW / "dataset.json"):
        raise ValueError("Dataset manifest changed")
    completed = {r["run_id"] for r in jsonl(RAW / "warm_trials.jsonl")}
    with (RAW / ".running").open("x", encoding="ascii") as lock:
        lock.write(str(os.getpid()))
    try:
        t, num_bytes = time.perf_counter(), 0
        for f in read(RAW / "dataset.json")["train_paths"]:
            num_bytes += len((SOURCE / f).read_bytes())
        append(RAW / "warm_events.jsonl", {"kind": "full_dataset_pre_read", "timestamp_utc": utc(),
               "bytes_read": num_bytes, "wall_seconds": time.perf_counter()-t, "evidence": "measured"})
        for entry in p["runs"]:
            if entry["run_id"] in completed:
                continue
            args = [sys.executable, "-B", str(Path(__file__).resolve()), "one", "--index", str(entry["order"])]
            env = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}
            stamp = utc()
            child = subprocess.run(args, cwd=ROOT, capture_output=True, encoding="utf-8", env=env)
            append(RAW / "warm_events.jsonl", {"kind": "trial", "run_id": entry["run_id"], "start_utc": stamp,
                   "end_utc": utc(), "exit_code": child.returncode, "stderr": child.stderr})
            if child.returncode:
                raise RuntimeError(child.stderr)
            got = json.loads(child.stdout)
            if (got["wall_seconds"] < 60 or got["warmup_actual_seconds"] < 30 or
                    got["cpu_seconds"] <= 0 or got["processed_images"] % entry["batch"]):
                raise ValueError("Measurement did not satisfy the protocol")
            append(RAW / "warm_trials.jsonl", got)
            completed.add(entry["run_id"])
            print(f"{utc()} {len(completed)}/{len(p['runs'])} {entry['run_id']}: {got['images_per_second']:.1f} images/s",
                  flush=True)
    finally:
        (RAW / ".running").unlink(missing_ok=True)


def summarize():
    fields = ("images_per_second", "cpu_seconds_per_image", "cpu_utilization_pct", "parent_cpu_seconds", "cpu_seconds",
              "peak_memory_mb", "peak_private_commit_mb", "end_tree_uss_mb", "process_tree_rss_mb",
              "host_other_cpu_cores_avg", "min_host_available_mb")
    rows = list(jsonl(RAW / "warm_trials.jsonl"))
    p = read(RAW / "plan.json")
    entries = {r["run_id"]: r for r in p["runs"]}
    if len(rows) != len(entries) or {r["run_id"] for r in rows} != set(entries):
        raise ValueError("Incomplete warm-cache results")
    configs = []
    for cid in sorted({e["config_id"] for e in entries.values()}):
        sub = [r for r in rows if r["config_id"] == cid]
        if len(sub) != 5:
            raise ValueError(f"Wrong replicate count for {cid}")
        for row in sub:
            if any(row[k] != v for k, v in entries[row["run_id"]].items()):
                raise ValueError("Plan identity mismatch")
            if not np.isclose(row["cpu_seconds"], row["parent_cpu_seconds"] + sum(row["worker_cpu_seconds"])):
                raise ValueError("Process-tree CPU counters do not reconcile")
        stages = sorted({k for r in sub for k in r["stage_wall_seconds"]})
        config = {k: sub[0][k] for k in ("config_id", "cores", "workers", "batch", "prefetch")}
        config.update(evidence="measured", n=5, cache_mode="warm",
                      ids=[r["run_id"] for r in sub], shared_batch_queue_mb=sub[0]["batch_buffer_bytes"]/1e6,
                      stats={k: mean_ci([r[k] for r in sub]) for k in fields},
                      stage_seconds_per_image={k: mean_ci([r["stage_wall_seconds"][k]/r["processed_images"]
                                                          for r in sub]) for k in stages})
        configs.append(config)
    dump(PROC / "warm_summary.json", {"evidence": "derived", "trials": len(rows), "configs": configs})
    flat = [{**{k:v for k,v in c.items() if k not in {"stats", "stage_seconds_per_image","ids"}},
             **{f"{k}_{stat}": s[stat] if s is not None else None for k,s in c["stats"].items()
                for stat in ("mean","ci95_low","ci95_high")}} for c in configs]
    with (PROC / "warm_summary.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(flat[0]))
        out.writeheader()
        out.writerows(flat)
    print(f"Validated {len(rows)} formal trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "plan", "run", "one", "smoke", "summarize"))
    parser.add_argument("--index", type=int, default=0)
    a = parser.parse_args()
    if a.action in {"one", "smoke"}:
        p = read(RAW / "plan.json")
        print(json.dumps(trial(p["runs"][a.index], p, smoke=a.action == "smoke"), allow_nan=False), flush=True)
    else:
        globals()[a.action]()
