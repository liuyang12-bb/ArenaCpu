"""Measure persistence of changed upgrade beneficiaries in drained Task 3.1 runs."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from task2_8_prepare import ROOT, read_json, write_json

POLICIES = ("host_aware", "host_upgrade", "gpu_norm", "idle", "host_rank", "gpu_rank")
SCOPES = ("all", "submission", "busy_960_1439", "drain")
METHOD = (
    "One observation per applied upgrade step that changed beneficiary vs Arena on that same state. "
    "Count consecutive 300 s execution intervals with identical node aliases and GPU counts per node, "
    "starting from the final snapshot of the decision round. Zero means overridden before execution. "
    "Physical GPU slots, host shares and speed changes are not compared. Repeated decisions can "
    "involve the same job. Scope uses the decision round, without truncating follow-up. "
    "Busy is the subset of submission rounds in [960,1440). Counts are descriptive, not independent."
)


def placement(nodes):
    # decisions record [alias, cards], snapshots append CPU and memory.
    key = tuple(sorted((node[0], node[1]) for node in nodes))
    if not key or len(set(n for n, _ in key)) != len(key) or any(c <= 0 for _, c in key):
        raise ValueError("Invalid upgrade placement")
    return key


def changed_steps(lines, nrounds):
    """Keep each upgrade separately, even when multiple steps affect one job."""
    starts = defaultdict(list)
    counts = Counter()
    last = -1
    for line in lines:
        d = json.loads(line)
        i = d["round"]
        if not 0 <= i < nrounds or i < last:
            raise ValueError("Decision outside run or out of order")
        last = i
        if d["kind"] == "arrival":
            continue
        if d["kind"] != "upgrade":
            raise ValueError("Unknown decision type")
        selected, incumbent = d["selected"], d["arena"]
        counts["upgrade_with_options"] += 1
        if selected is None:
            counts["upgrade_stopped"] += 1
            continue
        counts["upgrade_applied"] += 1
        if selected != incumbent:
            target = d["candidates"][selected][0]
            if target == d["candidates"][incumbent][0]:
                raise ValueError("Distinct candidates with the same upgrade beneficiary")
            counts["upgrade_changed_target"] += 1
            starts[i].append((target, placement(d["nodes"])))
    return starts, counts


def durations(lines, starts, nrounds):
    """Stream the execution log once. A later return to the layout does not restart a spell."""
    active = []
    count = 0
    for i, line in enumerate(lines):
        count += 1
        active.extend((i, job, nodes) for job, nodes in starts.get(i, ()))
        # Skip decoding potentially large idle spans between observations.
        if not active and count < nrounds and line.startswith(b'{"round":%d,' % i):
            continue
        row = json.loads(line)
        if row["round"] != i:
            raise ValueError("Missing or reordered execution round")
        if count == nrounds and (row["running"] or row["pending"]):
            raise ValueError("Final snapshot is not empty")
        if not active:
            continue
        running = {r["job"]: r["nodes"] for r in row["running"]}
        kept = []
        for start, job, nodes in active:
            if job in running and nodes == placement(running[job]):
                kept.append((start, job, nodes))
                continue
            if start == i:
                reason = "overwritten"
            elif job in running:
                reason = "relocated_or_resized"
            elif job in row["pending"]:
                reason = "pending"
            else:
                reason = "finished"
            yield start, i - start, reason
        active = kept
    if count != nrounds or active:
        raise ValueError("Truncated or overlong rounds log")


def summarize(observations):
    lengths = [length for length, _ in observations]
    reasons = Counter(reason for _, reason in observations)
    return dict(changed_steps=len(lengths), zero=lengths.count(0),
                at_least_1=sum(n >= 1 for n in lengths), at_least_5=sum(n >= 5 for n in lengths),
                at_least_20=sum(n >= 20 for n in lengths),
                median_rounds=median(lengths) if lengths else None,
                end_reasons=dict(sorted(reasons.items())))


def collect(folder):
    meta, metrics = (read_json(folder / name) for name in ("run.json", "metrics.json"))
    if (meta["policy"] not in POLICIES or "wall_seconds" not in meta
            or metrics["stop_reason"] != "drained" or metrics["completed"] != metrics["submitted"]
            or not 0 < meta["rounds"] <= metrics["rounds"]):
        raise ValueError(f"{folder}: expected a completed run with upgrade logging")
    stats = read_json(folder / "policy.json")
    with gzip.open(folder / "decisions.jsonl.gz", "rb") as decisions:
        starts, counts = changed_steps(decisions, metrics["rounds"])
    for k in ("upgrade_with_options", "upgrade_stopped", "upgrade_applied", "upgrade_changed_target"):
        if counts[k] != stats.get(k, 0):
            raise ValueError(f"{folder}: {k} inconsistent with policy log")
    scopes = {key: [] for key in SCOPES}
    with gzip.open(folder / "rounds.jsonl.gz", "rb") as rounds:
        for start, length, reason in durations(rounds, starts, metrics["rounds"]):
            event = length, reason
            scopes["all"].append(event)
            if start >= meta["rounds"]:
                scopes["drain"].append(event)
            else:
                scopes["submission"].append(event)
                if 960 <= start < 1440:
                    scopes["busy_960_1439"].append(event)
    if len(scopes["all"]) != counts["upgrade_changed_target"]:
        raise ValueError(f"{folder}: missing follow-up")
    report = dict(run=folder.name, policy=meta["policy"], cpu=meta["cpu"], seed=meta["seed"],
                  submission_rounds=meta["rounds"], swap_exceptions=meta["swap_exceptions"],
                  scopes={k: summarize(v) for k, v in scopes.items()})
    write_json(folder / "duration.json", dict(method=METHOD, **report))
    return report, scopes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args = p.add_mutually_exclusive_group()
    args.add_argument("--run", type=Path, help="Write duration.json for a single completed run")
    args.add_argument("--runs", type=Path, default=ROOT / "results/task3_1/runs",
                      help="Scan completed runs and also write duration.json one directory above")
    opts = p.parse_args()
    if opts.run:
        print(collect(opts.run)[0])
        return
    results, skipped = [], []
    pooled = defaultdict(lambda: {scope: [] for scope in SCOPES})
    for path in sorted(opts.runs.glob("*/run.json")):
        meta = read_json(path)
        if meta["policy"] not in POLICIES:
            continue
        if "wall_seconds" not in meta:
            skipped.append(path.parent.name)
            continue
        run, scopes = collect(path.parent)
        results.append(run)
        key = (run["submission_rounds"], run["policy"], run["cpu"])
        for scope, observations in scopes.items():
            pooled[key][scope].extend(observations)
        print(run["run"], run["scopes"]["all"], flush=True)
    if not results:
        raise ValueError("No completed runs with upgrade logging")
    groups = [dict(submission_rounds=n, policy=p, cpu=c,
                   scopes={key: summarize(values) for key, values in scopes.items()})
              for (n, p, c), scopes in sorted(pooled.items())]
    write_json(opts.runs.parent / "duration.json",
               dict(method=METHOD, skipped_incomplete=skipped, runs=results, pooled_steps=groups))


if __name__ == "__main__":
    main()
