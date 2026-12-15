"""Check the 12-core closed-loop capacity pair at the same event cutoffs."""

from collections import Counter
import gzip
from itertools import islice
import json
from math import fsum, isclose
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_simulate import CATALOG, advance
from task3_0_load import INTERVAL, audit


RESULT = ROOT / "results/task3_0"
INPUTS = ("job", "arrive_round", "batch", "model_key", "input_iter", "family", "requested_gpus",
          "k_samples_per_s", "reference_seconds", "reference_device_key", "reference_source", "template")
PREFIX = 1374  # First failed event in the unguarded 62.5 GB control
WINDOWS = {"0-239": (-1, 239), "960-1373": (959, 1373), "0-1373": (-1, 1373),
           "960-1439": (959, 1439), "all": (-1, 1439)}


def verify_prefix(path, config):
    failed = RESULT / "failed/c12_ram62"
    original = read_json(failed / "run.json")
    if not original.items() <= config.items():
        raise ValueError("Failed and guarded controls differ in original inputs")
    events = read_json(path / "swap_events.json")
    if (config.get("guard_sha256") != digest(ROOT / "tools/task3_0_guarded.py")
            or len(events) != config.get("swap_exceptions") or not events
            or not all(x["unchanged"] and x["line"] == 835 for x in events)):
        raise ValueError("Unexpected swap handling")
    with gzip.open(failed / "rounds.jsonl.gz", "rb") as plain, gzip.open(path / "rounds.jsonl.gz", "rb") as rerun:
        for i, row in enumerate(plain):
            if row != next(rerun):
                raise ValueError(f"Different control snapshots at {i}")
        if i + 1 != PREFIX or json.loads(next(rerun))["interval_start_s"] != events[0]["timer"]:
            raise ValueError("First guarded round does not match end of failed replay")
    return {"identical_unguarded_prefix_rounds": PREFIX, "swap_events": events,
            "unguarded_rounds_sha256": digest(failed / "rounds.jsonl.gz")}


def checked_rows(path, jobs, snapshots):
    # Snapshot t already includes the execution of interval t-1. Pending jobs
    # make no progress. Verify the ledger at each execution and at cutoff.
    remaining = {name: r["input_iter"] for name, r in jobs.items()}
    snapshots[-1] = dict.fromkeys(jobs, 0.)
    with gzip.open(path / "rounds.jsonl.gz", "rt", encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if i in (239, 959, PREFIX - 1, 1439):
                snapshots[i] = {name: 1 - value / jobs[name]["input_iter"]
                                for name, value in remaining.items()}
            for task in row["running"]:
                name = task["job"]
                if not isclose(task["remaining_iterations"], remaining[name], abs_tol=1e-7):
                    raise ValueError(f"Unmatched work for {name} at {i}")
                if i < 1439:
                    cards = sum(n for _, n, *_ in task["nodes"])
                    debt = min(10 * cards, 40) if task["changed"] else 0
                    rate = task["effective_samples_per_s"] / jobs[name]["batch"]
                    remaining[name], _ = advance(remaining[name], rate, INTERVAL, debt)
            yield row
    if any(not isclose(remaining[name], rec["remaining_iterations"], abs_tol=1e-7)
           or (remaining[name] == 0) != ("completion_time_s" in rec) for name, rec in jobs.items()):
        raise ValueError("Work reconstruction does not match jobs.json")


def measure(path, config, records):
    jobs = {rec["job"]: rec for rec in records}
    snapshots = {}
    report = audit(config, records, checked_rows(path, jobs, snapshots))
    windows = report["windows"]
    with gzip.open(path / "rounds.jsonl.gz", "rt", encoding="utf-8") as stream:
        first = json.loads(next(stream))
        cutoff = first["interval_start_s"] + PREFIX * INTERVAL
        prefix_records = [r.copy() for r in records if r["arrive_round"] < PREFIX]
        for r in prefix_records:
            if r.get("completion_time_s", 0) >= cutoff:
                del r["completion_time_s"]
        stream.seek(0)
        prefix = audit(dict(config, rounds=PREFIX), prefix_records, map(json.loads, islice(stream, PREFIX)))
    windows["0-1373"] = prefix["windows"]["all"]
    windows["960-1373"] = prefix["windows"]["960-1373"]
    metrics = read_json(path / "metrics.json")
    if (windows["all"]["rounds"] != 1440 or metrics["rounds"] != 1440 or metrics["gpu_runtime_modules"]
            or metrics["completed"] != windows["all"]["completions"]
            or metrics["submitted"] != len(jobs) or (path / "stderr.log").stat().st_size):
        raise ValueError("Invalid or incomplete run")
    summary = {}
    for key, (before, end) in WINDOWS.items():
        item = windows[key]
        eligible = [j for j, r in jobs.items() if r["arrive_round"] <= end]
        done = fsum(snapshots[end][j] for j in eligible)
        work = {j: snapshots[end][j] - snapshots[before][j] for j in eligible}
        summary[key] = {
            "arrivals_in_window": item["arrivals"], "arrivals_through_cutoff": len(eligible),
            "completions_in_window": item["completions"], "unfinished_at_cutoff": item["unfinished_jobs"],
            "pending_job_seconds": item["queue"]["pending_job_seconds"],
            "rounds_with_pending": item["queue"]["rounds_with_pending"],
            "peak_pending": item["queue"]["peak_pending"],
            "mean_gpu_allocation_pct": item["mean_gpu_allocation_pct"],
            "progress_equivalents_in_window": fsum(work.values()),
            "progress_by_template_in_window": {
                t: fsum(value for j, value in work.items() if jobs[j]["template"] == t)
                for t in sorted({r["template"] for r in records})},
            "mean_completed_fraction_pct_through_cutoff": 100 * done / len(eligible)}
    return summary, snapshots


def main():
    paths = [RESULT / "controls" / f"c12_ram{suffix}" for suffix in ("62", "125")]
    configs = [read_json(p / "run.json") for p in paths]
    expected = dict(cpu=12, rounds=1440, skip_rounds=0, max_drain_rounds=0, policy="share",
                    input_map="cards", overhead="arena", supply=1.1, percent=50, seed=2901,
                    observation_complete=True, fast=True, observe=False,
                    catalog_sha256=digest(CATALOG), arena_commit=read_json(CATALOG)["arena_commit"])
    for key, script in (("fast_extra", "task3_0_fast_extra"), ("fast", "task3_0_fast"),
                        ("executor", "task2_9_simulate"), ("launcher", "task3_0_indexed"),
                        ("observer", "task3_0_observe")):
        expected[key + "_sha256"] = digest(ROOT / "tools" / f"{script}.py")
    for cfg, ram in zip(configs, (62.5, 125)):
        if cfg["ram"] != ram or (ram == 125 and cfg.get("swap_exceptions")) or not expected.items() <= cfg.items():
            raise ValueError(f"Unexpected inputs or version in {ram} GB control")
    changed = {k for k in configs[0].keys() | configs[1].keys() if configs[0].get(k) != configs[1].get(k)}
    if changed - {"ram", "wall_seconds", "guard_sha256", "swap_exceptions"}:
        raise ValueError(f"Unpaired manifest keys: {changed}")
    prefix = verify_prefix(paths[0], configs[0])
    records = [read_json(p / "jobs.json") for p in paths]
    signatures = [[tuple(job[k] for k in INPUTS) for job in jobs] for jobs in records]
    if signatures[0] != signatures[1]:
        raise ValueError("Mismatched job inputs")
    (low, left), (high, right) = [measure(*args) for args in zip(paths, configs, records)]
    diff = {}
    for key, (_, end) in WINDOWS.items():
        delta = {k: high[key][k] - v for k, v in low[key].items() if isinstance(v, (float, int))}
        delta["progress_by_template_in_window"] = {
            t: high[key]["progress_by_template_in_window"][t] - value
            for t, value in low[key]["progress_by_template_in_window"].items()}
        direction = Counter()
        for record in records[0]:
            name = record["job"]
            if record["arrive_round"] <= end:
                gap = right[end][name] - left[end][name]
                direction["tied" if abs(gap) < 1e-9 else "ahead" if gap > 0 else "behind"] += 1
        delta["paired_progress_at_cutoff"] = dict(direction)
        diff[key] = delta
    files = ("run.json", "jobs.json", "rounds.jsonl.gz", "metrics.json")
    write_json(RESULT / "memory/pair.json", {
        "input_hashes": {p.name: {name: digest(p / name) for name in files} for p in paths},
        "analysis_sha256": digest(Path(__file__)), "load_audit_sha256": digest(ROOT / "tools/task3_0_load.py"),
        "checked_job_keys": INPUTS, "different_manifest_fields": sorted(changed),
        "primary_prefix": prefix, "supplementary_only": ["960-1439", "all"],
        "scope": "Completion and normalized work credited at events. Queue uses post-decision pending intervals. No drain.",
        "ram62.5": low, "ram125": high, "ram125_minus_62.5": diff})
    print(json.dumps(diff, indent=2))


if __name__ == "__main__":
    main()
