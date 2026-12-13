"""Verify native results and independently compare the GPU placement observers."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.verify_arena_runs import DIRS, collect

BASE = ROOT/"results/arena_baseline"
OUT = ROOT/"results/task2_7"
FIELDS = ("round_id", "simulated_time", "gpu_placement_sha256", "running_aliases", "completed",
          "stored_throughput", "jct", "makespan", "sched_overhead_event_count")


def snapshots(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def parse_native(log):
    """Only native stdout, keeping observed events and recorded hardware availability."""
    result = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if m := re.search(r"Event-stream scheduling round:\s+(\d+)", line):
            result.append({"round_id": int(m[1]), "completed_jobs_native_line": None,
                           "running_at_start": None, "idle_gpu_at_start": None, "average_overhead": None,
                           "gpu_change_decisions": []})
        elif result:
            row = result[-1]
            if line.startswith("[I] Runtime job status:"):
                row["running_at_start"] = int(re.search(r"(\d+) in running", line)[1])
            elif line.startswith("[I] Idle GPU num in cluster:"):
                row["idle_gpu_at_start"] = line.split(":",1)[1].strip()
            elif line.startswith("[I] The following jobs are completed and ended:"):
                row["completed_jobs_native_line"] = line.split(":",1)[1].strip()
            elif line.startswith("[I] Current global average scheduling overhead (s):"):
                row["average_overhead"] = float(line.split(":",1)[1])
            elif ("Job alias:" in line or "Scheduling Job alias" in line or "Modifying info" in line) and (
                "Prev GPU" in line or "Job GPU num:" in line):
                # Stable aliases only, exclude any wall-clock times or UUIDs.
                row["gpu_change_decisions"].append(line.strip())
    return result


def metric_proof(run, expected):
    meta = read(run/"run.json")
    if meta.get("exit_code") != 0 or meta.get("rounds_requested") != expected:
        raise ValueError(f"Native run not yet complete or failed: {run}")
    values, info = collect(run)
    object_files = {}
    for name in ("resched_num","sched_overhead"):
        path = run/"metrics"/name/f"crius_{name}.npy"
        with path.open("rb") as f:
            version = np.lib.format.read_magic(f)
            if version != (1,0):
                raise ValueError(f"Unexpected native object file version {version}: {path}")
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
            if not dtype.hasobject or shape != () or not f.read(1):
                raise ValueError(f"Native dictionary file is not populated: {path}")
        object_files[name] = {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest(),
                              "verification": "native NumPy object header and nonempty payload; no unpickling"}
    info["native_dictionary_files"] = object_files
    parsed = parse_native(run/"stdout.log")
    if len(parsed) != expected or any(row["completed_jobs_native_line"] is None for row in parsed):
        raise ValueError(f"Native scheduler completion log incomplete: {run}")
    return values, info, parsed


def historical_prefix(values, orig_log):
    brief, prev, brief_log = metric_proof(BASE/"philly_100_crius_cpu", 100)
    complete_count = len(brief["jct"])
    checks = {"throughput_first_100": np.array_equal(values["thr"][:100], brief["thr"]),
              "completed_jct_first_100": np.array_equal(values["jct"][:complete_count], brief["jct"]),
              "completed_queue_first_100": np.array_equal(values["queuing_time"][:complete_count],
                                                          brief["queuing_time"][:complete_count]),
              "completed_events_first_100": [r["completed_jobs_native_line"] for r in orig_log[:100]] ==
                                            [r["completed_jobs_native_line"] for r in brief_log]}
    return {k: bool(v) for k, v in checks.items()}


def original(expected=2000, original=BASE/"crius_2000_cpu", save=True):
    values, info, orig_log = metric_proof(original, expected)
    checks = historical_prefix(values,orig_log)
    proof = {**info, "evidence": "derived", "prefix": checks, "queue_prefix_scope": "completed jobs only",
             "native_mean_final_job_scheduling_overhead_s": orig_log[-1]["average_overhead"],
             "max_completed_job_jct_s": float(np.max(values["jct"])) if len(values["jct"]) else None}
    if save:
        write(OUT/"original_validation.json", proof)
    if not all(checks.values()):
        raise ValueError("Native 2,000-round baseline differs from the existing 100-round prefix")
    return proof


def checkpoint(path=BASE/"crius_2000_cpu"):
    """Verify the first 100 rounds of a running baseline without claiming success."""
    manifest = read(path/"run.json")
    log = parse_native(path/"stdout.log")
    policy = manifest["policy"]
    values = {kind: np.load(path/"metrics"/directory/f"{policy}_{kind}.npy",allow_pickle=False)
              for kind,directory in DIRS.items()}
    if len(values["thr"]) < 100 or [r["round_id"] for r in log[:100]] != list(range(100)):
        raise ValueError("The first 100 rounds are not available")
    proof = {"stage": "live checkpoint, not the final acceptance", "evidence": "derived",
             "last_logged_round_id": log[-1]["round_id"], "stored_throughput_rounds": len(values["thr"]),
             "native_process_exit_code": manifest.get("exit_code"), "prefix": historical_prefix(values,log),
             "queue_prefix_scope": "completed jobs only"}
    write(OUT/"native_prefix_checkpoint.json",proof)
    if not all(proof["prefix"].values()):
        raise ValueError("Live native data differs from the 100-round historical prefix")
    return proof


def compare(native, reference, full, rounds, destination):
    native_values, n_info, native_rows = metric_proof(native, rounds)
    ref_values, r_info, ref_rows = metric_proof(reference, rounds)
    full_values, f_info, full_rows = metric_proof(full, rounds)
    meta = [read(x/"run.json") for x in (native, reference, full)]
    for key in ("inputs", "commit", "policy", "rounds_requested", "python_executable"):
        if meta[1][key] != meta[2][key] or meta[0][key] != meta[2][key]:
            raise ValueError(f"Non-identical launcher metadata for {key}")
    traces = [list(snapshots(p/"state_proofs.jsonl.gz")) for p in (reference, full)]
    if any([r["round_id"] for r in a] != list(range(rounds)) for a in traces):
        raise ValueError("Incomplete observer proof")
    checks, first_mismatch, table = {}, {}, []

    def compare_rounds(key, match):
        misses = [i for i,same in enumerate(match) if not same]
        checks[key] = len(misses)
        first_mismatch[key] = misses[0] if misses else None

    for field in FIELDS:
        compare_rounds("reference_vs_full_"+field,(a[field] == b[field] for a,b in zip(*traces)))
    for name,mode_values in (("reference",ref_values),("full",full_values)):
        for key,a in native_values.items():
            b = mode_values[key]
            if key=="thr":
                compare_rounds("ordinary_"+name+"_"+key,(a == b))
            else:
                checks["ordinary_"+name+"_"+key] = 0 if np.array_equal(a,b) else 1
    for field in ("completed_jobs_native_line","running_at_start","idle_gpu_at_start","gpu_change_decisions"):
        compare_rounds("native_logs_"+field,(a[field]==b[field]==c[field]
                                           for a,b,c in zip(native_rows,ref_rows,full_rows)))
    for i, (ref, ins) in enumerate(zip(*traces)):
        row = {"round_id": i, "evidence": "derived", "native_throughput": float(native_values["thr"][i]),
               "observer_throughput": float(full_values["thr"][i]),
               "throughput_difference": float(full_values["thr"][i]-native_values["thr"][i]),
               "stable_running_set_equal": ref["running_aliases"]==ins["running_aliases"],
               "stable_gpu_placement_equal": ref["gpu_placement_sha256"]==ins["gpu_placement_sha256"],
               "stable_completion_equal": ref["completed"]==ins["completed"],
               "native_cumulative_mean_scheduling_s": native_rows[i]["average_overhead"],
               "full_cumulative_mean_scheduling_s": full_rows[i]["average_overhead"],
               "isolated_observer_seconds": ins["observer_seconds"]}
        table.append(row)
    with (destination/"round_validation.csv").open("w", newline="", encoding="utf-8") as f:
        c = csv.DictWriter(f, fieldnames=list(table[0]))
        c.writeheader()
        c.writerows(table)
    complete = [v for r in traces[1] for v in r["completed"]]
    proof = {"evidence": "derived", "rounds": rounds, "matched": not any(checks.values()),
             "mismatch_counts": checks, "first_mismatching_round_id": first_mismatch,
             "original": n_info, "reference": r_info, "observed": f_info,
             "makespan_scope": "maximum completed end timestamp minus first trace timestamp; right censored",
             "completed_trace_makespan_s": max((v[1]+v[3] for v in complete), default=traces[1][0]["simulated_time"]-300)
                       -(traces[1][0]["simulated_time"]-300),
             "max_completed_job_jct_s": max((v[2] for v in complete), default=None),
             "original_final_mean_scheduling_overhead_s": native_rows[-1]["average_overhead"],
             "observed_final_mean_scheduling_overhead_s": full_rows[-1]["average_overhead"],
             "mean_post_scheduler_observation_s": statistics.fmean(t["isolated_observer_seconds"] for t in table)}
    write(destination/"instrumentation_validation.json", proof)
    if not proof["matched"]:
        raise ValueError(f"Observer match failed: {checks}")
    return proof


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("original","checkpoint","compare","smoke"))
    a = cli.parse_args()
    if a.action == "original":
        v = original()
    elif a.action == "checkpoint":
        v = checkpoint()
    elif a.action == "compare":
        v = compare(BASE/"crius_2000_cpu", OUT/"crius_2000_ref", OUT/"crius_2000_instrumented", 2000, OUT)
    else:
        v = compare(OUT/"smoke-original-check", OUT/"smoke-ref-check", OUT/"smoke-full-check", 3, OUT/"smoke-full-check")
    print(json.dumps(v, indent=2, allow_nan=False))
