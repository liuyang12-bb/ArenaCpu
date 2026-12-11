"""Run the six Task 2.5 trials through the unchanged Task 2 measurement entry point."""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import ctypes as C
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/cpu_benchmark/long_window"
SHORT = ROOT / "results/cpu_benchmark/plan.json"
sys.path.insert(0, str(ROOT))
from benchmark.analysis.aggregate import check_record, jsonl  # noqa: E402
from benchmark.common.runner import configs  # noqa: E402
from benchmark.common.system_info import machine_info  # noqa: E402
from tools.task2_5_provenance import text_digest_matches  # noqa: E402


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def digest(path):
    with path.open("rb") as file:
        from hashlib import file_digest
        return file_digest(file, "sha256").hexdigest()


def append(path, obj):
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


def prepare(path, *, order_seed=250261211):
    short = json.loads(SHORT.read_text(encoding="utf-8"))
    short_configs = {r["config_id"]: r for r in short["runs"]
                     if r["replicate"] == 1 and r["affinity_kind"] == "physical"
                     and (r["cpu_cores"], r["num_workers"]) in ((4, 2), (8, 4))
                     and r["prefetch_factor"] == 2
                     and (r["batch_size"], r["sequence_length"]) in ((64, None), (8, 512))}
    if len(short_configs) != 6:
        raise ValueError("Expected six exact Task 2 counterparts")
    host = machine_info()
    available = {(x["scenario"], x["cpu_cores"], x["num_workers"], x["batch_size"], x["sequence_length"],
                  x["prefetch_factor"], tuple(x["cpu_affinity"])) for x in configs(host)}
    for r in short_configs.values():
        key = tuple(r[k] for k in ("scenario", "cpu_cores", "num_workers", "batch_size", "sequence_length",
                                    "prefetch_factor")) + (tuple(r["cpu_affinity"]),)
        if key not in available:
            raise ValueError(f"Current topology cannot reproduce {key}")
    data = ROOT / short["data_dir"]
    source_files = {"wide_resnet": "raw/imagenette2-160.tgz", "gpt": "raw/wikitext103_test.parquet"}
    for source, relative in source_files.items():
        manifest = json.loads((data / source / "manifest.json").read_text(encoding="utf-8"))
        if digest(data / relative) != short["datasets"][source]["source_sha256"]:
            raise ValueError(f"Pinned dataset hash mismatch: {source}")
        for name, hash_value in manifest.get("prepared_sha256", {}).items():
            if digest(data / source / name) != hash_value:
                raise ValueError(f"Prepared data hash mismatch: {name}")
    verify_sources(short)
    rng, items, trials = random.Random(order_seed), list(short_configs.values()), []
    for rep in (1, 2, 3):
        rng.shuffle(items)
        for cfg in items:
            trials.append({**cfg, "replicate": rep, "order_index": len(trials)+1,
                           "cohort": "long_window", "warmup_seconds": 30., "measurement_seconds": 60.,
                           "run_id": f"{cfg['config_id']}-long-r{rep}"})
    plan = {**short, "profile": "long_window", "created_utc": utc(), "host": host,
            "short_window_plan_sha256": digest(SHORT), "planned_configs": 6, "planned_runs": len(trials),
            "replicates": 3, "random_order_seed": order_seed, "runs": trials,
            "telemetry_interval_s": 5, "frequency_method": "Windows CallNtPowerInformation ProcessorInformation"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
    print(f"Prepared {len(trials)} independent long-window trials", flush=True)


def verify_sources(plan):
    for path, value in plan["source_sha256"].items():
        if not text_digest_matches(ROOT / path, value):
            raise ValueError(f"Task 2 measurement source has changed: {path}")


class ProcessorPowerInformation(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in ("number", "max_mhz", "current_mhz", "mhz_limit", "max_idle_state",
                                          "current_idle_state")]


class SystemPowerStatus(C.Structure):
    _fields_ = [(n, C.c_ubyte) for n in ("ac_line", "battery_flag", "battery_pct", "system_status_flag")] + [
        ("lifetime", C.c_uint32), ("full_lifetime", C.c_uint32)]


def telemetry(cpus, seconds):
    row = {"utc": utc(), "seconds_from_launch": seconds, "host_available_bytes": psutil.virtual_memory().available}
    if os.name == "nt":
        stats = (ProcessorPowerInformation * psutil.cpu_count())()
        function = C.WinDLL("PowrProf").CallNtPowerInformation
        function.argtypes = [C.c_int, C.c_void_p, C.c_uint32, C.c_void_p, C.c_uint32]
        function.restype = C.c_uint32
        code = function(11, None, 0, C.byref(stats), C.sizeof(stats))
        row["frequency_status"] = f"0x{code:08x}"
        row["frequency_by_cpu"] = [{"cpu": p.number, "current_mhz": p.current_mhz, "max_mhz": p.max_mhz,
                                    "mhz_limit": p.mhz_limit} for p in stats if p.number in cpus] if not code else []
        power = SystemPowerStatus()
        if C.WinDLL("kernel32").GetSystemPowerStatus(C.byref(power)):
            row["ac_line"] = {0: "battery", 1: "ac", 255: "unknown"}.get(power.ac_line, "unknown")
            row["battery_pct"] = power.battery_pct if power.battery_pct <= 100 else None
            row["battery_saver_flag"] = power.system_status_flag
    return row


def run(path):
    out = path.parent
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan["profile"] != "long_window" or plan["planned_runs"] != 18:
        raise ValueError("Supply the independent Task 2.5 plan")
    verify_sources(plan)
    existing = {x["run_id"] for x in jsonl(out / "trials.jsonl")}
    failures = []
    lock = out / ".running"
    with lock.open("x", encoding="ascii") as file:
        file.write(str(os.getpid()))
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            for cfg in plan["runs"]:
                rid = cfg["run_id"]
                if rid in existing:
                    continue
                start = time.monotonic()
                start_utc = utc()
                job = executor.submit(subprocess.run, [sys.executable, "-B", "-m", "benchmark.common.runner", "one",
                                                      str(path.resolve()), str(cfg["order_index"])],
                                      cwd=ROOT, env={**os.environ, **plan["environment"]}, capture_output=True,
                                      encoding="utf-8")
                while True:
                    try:
                        row = telemetry(cfg["cpu_affinity"], time.monotonic() - start)
                    except (OSError, ValueError) as error:
                        row = {"utc": utc(), "seconds_from_launch": time.monotonic() - start, "error": str(error)}
                    append(out / "telemetry.jsonl", {**row, "run_id": rid, "launch_utc": start_utc})
                    try:
                        child = job.result(timeout=plan["telemetry_interval_s"])
                        break
                    except TimeoutError:
                        continue
                event = {"run_id": rid, "start_utc": start_utc, "completed_utc": utc(),
                         "exit_code": child.returncode, "wall_seconds": time.monotonic() - start, "stderr": child.stderr}
                if child.returncode == 0:
                    try:
                        raw = json.loads(child.stdout)
                        if raw["profile"] != "long_window":
                            raise ValueError("Unexpected result profile")
                        check_record({**raw, "profile": "formal"}, cfg, plan)
                        append(out / "trials.jsonl", {**raw, "evidence": "measured"})
                        existing.add(rid)
                    except (ValueError, KeyError) as error:
                        event.update(exit_code=1, validation_error=str(error))
                if event["exit_code"]:
                    failures.append(rid)
                    event["stdout"] = child.stdout
                append(out / "events.jsonl", event)
                print(f"{event['completed_utc']} {len(existing)}/18 {rid}, exit {event['exit_code']}", flush=True)
                if len(failures) >= 3:
                    break
    finally:
        lock.unlink(missing_ok=True)
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "probe"))
    parser.add_argument("--plan", type=Path, default=OUT / "plan.json")
    args = parser.parse_args()
    if args.action == "plan":
        prepare(args.plan)
    elif args.action == "probe":
        print(json.dumps(telemetry([0, 2, 4, 6, 8, 10, 12, 14], 0), indent=2))
    else:
        raise SystemExit(run(args.plan))
