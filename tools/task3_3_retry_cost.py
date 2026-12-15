"""Decompose the Philly Retry-only minus Host-Rank cost after observing admissions.

Positive differences mean longer times. Group membership is defined by Retry-only,
so these paired differences are descriptive and cannot identify causal effects.
Run time is JCT minus the initial wait and any subsequent waits for resumption.
Each group's contributions use all jobs in the seed as the denominator. Total
rows sum seconds and job occurrences but average contributions equally over seeds.
"""
import argparse
import json
from pathlib import Path
from statistics import fmean

from task3_1_analysis import check_pair
from task3_3_analysis import DEFAULT
from task3_3_load import write_csv
from task3_3_matrix import SEEDS
from task3_3_scenarios import load_cell


GROUPS = ("direct", "other", "all")
METRICS = ("queue", "run", "jct")


def admissions(path, retry):
    """Count all accepted events but group each job only once per seed."""
    with path.open(encoding="utf-8") as stream:
        events = list(map(json.loads, stream))
    for e in events:
        job = retry.jobs[e["job"]]
        if not (e["requested"] == job["requested_gpus"] and
                0 < e["allocated"] == sum(e["layout"]) <= e["tried"] == e["current"] // 2 and
                job["arrive_round"] <= e["round"] < retry.metrics["rounds"] and
                isinstance(e["restart"], bool)):
            raise ValueError(f"Unexpected retry admission in {path}")
    return events


def times(run, ids):
    jobs = [run.jobs[j] for j in ids]
    queue = sum(j["queue_s"] for j in jobs)
    jct = sum(j["jct_s"] for j in jobs)
    initial = sum(j["start_time_s"] - (j["completion_time_s"] - j["jct_s"]) for j in jobs)
    return dict(queue=queue, run=jct - queue, jct=jct, initial=initial, resume=queue - initial)


def seed_rows(root, cpu, seed):
    share, host, retry = (load_cell(root, "philly", cpu, seed, p)
                          for p in ("share", "host_rank", "retry_only"))
    check_pair(host, retry)
    check_pair(host, share)
    events = admissions(root / "task3_3/runs" / retry.name / "admissions.jsonl", retry)
    direct = {e["job"] for e in events}
    jobs = set(host.jobs)
    baseline = sum(j["jct_s"] for j in share.jobs.values())
    for group, ids in zip(GROUPS, (direct, jobs - direct, jobs), strict=True):
        admitted = [e for e in events if e["job"] in ids]
        shorter = {j for j in ids if retry.jobs[j]["queue_s"] < host.jobs[j]["queue_s"]}
        longer = {j for j in ids if retry.jobs[j]["jct_s"] > host.jobs[j]["jct_s"]}
        row = dict(scenario="philly", cpu=cpu, seed=seed, group=group, policy="retry_only",
                   control="host_rank", jobs=len(ids), distinct_job_ids=len(ids), all_jobs=len(jobs),
                   accepted_events=len(admitted), accepted_arrivals=sum(not e["restart"] for e in admitted),
                   accepted_restarts=sum(e["restart"] for e in admitted),
                   shorter_queue=len(shorter), longer_jct=len(longer),
                   shorter_queue_longer_jct=len(shorter & longer), all_share_jct_s=baseline)
        a, b = times(retry, ids), times(host, ids)
        for key in a:
            row[f"host_rank_{key}_s"] = b[key]
            row[f"retry_only_{key}_s"] = a[key]
            row[f"delta_{key}_s"] = a[key] - b[key]
        for key in METRICS:
            # Every term uses the same denominator, including the waiting component.
            delta = row[f"delta_{key}_s"]
            row[f"delta_{key}_per_all_job_s"] = delta / len(jobs)
            row[f"delta_{key}_share_jct_pp"] = 100 * delta / baseline
        yield row, ids


def analyze(root):
    for cpu in (3, 6):
        grouped = {g: [] for g in GROUPS}
        identities = {g: set() for g in GROUPS}
        for seed in SEEDS:
            for row, ids in seed_rows(root, cpu, seed):
                grouped[row["group"]].append(row)
                identities[row["group"]].update(ids)
                yield row
        for group, rows in grouped.items():
            total = dict(rows[0], seed="total", distinct_job_ids=len(identities[group]))
            for key in total:
                if key in ("scenario", "cpu", "seed", "group", "policy", "control", "distinct_job_ids"):
                    continue
                combine = fmean if key.endswith(("_per_all_job_s", "_share_jct_pp")) else sum
                total[key] = combine(r[key] for r in rows)
            yield total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=DEFAULT.parent)
    p.add_argument("--out", type=Path, default=DEFAULT / "scenarios")
    args = p.parse_args()
    rows = list(analyze(args.results))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "retry_cost.csv", rows)
    print(len(rows), "Philly retry cost rows")


if __name__ == "__main__":
    main()
