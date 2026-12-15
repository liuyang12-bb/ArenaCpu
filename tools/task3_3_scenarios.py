"""Explore one input factor at a time in the existing 1,280-GPU replays.

Scenarios are reported separately. Helios4 reuses Helios, and dev is in-sample.
Savings sum over each seed's cohort, then average equally across paired seeds.
"""
import argparse
from collections import defaultdict
from math import ceil, isclose
from pathlib import Path
from statistics import fmean

from task3_1_analysis import check_pair, load_run
from task3_2_analysis import paired
from task3_3_analysis import CONTROLS, DEFAULT, POLICIES, aggregate
from task3_3_load import write_csv
from task3_3_matrix import Cell, SEEDS, dirname
from task3_3_run import COUNTS, TRACES


KEY = ("scenario", "cpu", "policy", "control", "factor", "level")
METRICS = ("mean_jct", "p95_jct", "mean_queue")
DELTAS = tuple(m + s for m in METRICS for s in ("_gain_pct", "_reduction_s"))
ABSOLUTE = tuple(prefix + m + "_s" for m in METRICS for prefix in ("", "control_"))
FIELDS = ABSOLUTE + DELTAS + ("share_slower_over_10pct", "total_jct_saved_s", "total_queue_saved_s")


def pressure_levels(jobs):
    """Earlier requests still active under immediate starts and reference durations.

    Exclude all same-round arrivals and jobs ending at this round's boundary.
    This offered demand uses no observed starts, allocation decisions or JCT.
    """
    events = defaultdict(int)
    for r in jobs.values():
        start, cards = r["arrive_round"], r["requested_gpus"]
        if r["reference_seconds"] <= 0 or cards <= 0:
            raise ValueError("Invalid requested work")
        events[start + 1] += cards
        events[start + ceil(r["reference_seconds"] / 300)] -= cards
    levels = {}
    active = 0
    for t in sorted(set(events) | {r["arrive_round"] for r in jobs.values()}):
        active += events[t]
        levels[t] = "low" if active < 640 else "medium" if active < 960 else "high"
    return {j: levels[r["arrive_round"]] for j, r in jobs.items()}


def cohorts(jobs, cross=False):
    pressure = pressure_levels(jobs)
    groups = defaultdict(list)
    for j, r in sorted(jobs.items()):
        n = r["requested_gpus"]
        if n not in (1, 2, 4, 8, 16):
            raise ValueError(f"Unexpected requested GPU count for {j}")
        labels = dict(all="all", requested_gpus=str(n), gpu_group="1-4" if n <= 4 else "8-16",
                      family=r["family"], template=r["template"],
                      reference_gpu=r["reference_device_key"].split("_")[1], pressure=pressure[j])
        if cross:
            labels["request_pressure"] = labels["gpu_group"] + "_" + pressure[j]
        for key in labels.items():
            groups[key].append(j)
    return groups


def seed_rows(scenario, runs, cross=False):
    if set(runs) != set(POLICIES):
        raise ValueError("Incomplete four-policy comparison")
    a = runs["joint_retry"]
    for policy, run in runs.items():
        if run.manifest["policy"] != policy or run.manifest["execution_policy"] != "share":
            raise ValueError(f"Unexpected policy in {run.name}")
        if run is not a:
            check_pair(a, run)
    for (factor, level), ids in cohorts(a.jobs, cross).items():
        for control in CONTROLS:
            b = runs[control]
            result = paired(a, b, ids)
            for name in ("jct", "queue"):
                field = name + "_s"
                result[f"total_{name}_saved_s"] = sum(b.jobs[j][field] - a.jobs[j][field] for j in ids)
            yield dict(scenario=scenario, cpu=a.manifest["cpu"], policy="joint_retry", control=control,
                       factor=factor, level=level, seed=a.manifest["seed"], jobs=len(ids),
                       guarded=bool(a.guards or b.guards),
                       all_three_better=result["jct_and_queue_better"] and result["p95_jct_reduction_s"] > 0,
                       **{k: result[k] for k in FIELDS})


def summarize(rows):
    for key, records in aggregate(rows, KEY):
        seeds = sorted(r["seed"] for r in records)
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate seed within {key}")
        sizes = [r["jobs"] for r in records]
        row = dict(**key, seeds="|".join(map(str, seeds)), pairs=len(seeds), jobs=sum(sizes),
                   mean_jobs=fmean(sizes), min_jobs=min(sizes), max_jobs=max(sizes),
                   unguarded_pairs=sum(not r["guarded"] for r in records),
                   mean_jct_wins=sum(r["mean_jct_reduction_s"] > 0 for r in records),
                   p95_jct_wins=sum(r["p95_jct_reduction_s"] > 0 for r in records),
                   queue_wins=sum(r["mean_queue_reduction_s"] > 0 for r in records),
                   queue_ties=sum(r["mean_queue_reduction_s"] == 0 for r in records),
                   all_three_wins=sum(r["all_three_better"] for r in records))
        for field in FIELDS:
            values = [r[field] for r in records]
            # A single zero control queue makes that group's percentage undefined.
            row[field] = None if None in values else fmean(values)
            if field in DELTAS:
                row["min_" + field] = None if None in values else min(values)
                row["max_" + field] = None if None in values else max(values)
        yield row


def breakdown(rows, keys):
    """Use Share as a common denominator, holding the order of additions fixed."""
    for group, records in aggregate(rows, keys):
        increments = []
        for _, matched in aggregate(records, ("seed",)):
            versions = {r["control"]: r for r in matched}
            if len(matched) != 3 or set(versions) != set(CONTROLS):
                raise ValueError("Need exactly three controls")
            if len({(r["jobs"], r["mean_jct_s"], r["mean_queue_s"]) for r in matched}) != 1:
                raise ValueError("Different candidate cohorts")
            output = {}
            for field in ("mean_jct_s", "mean_queue_s"):
                a, b, c = [versions[k]["control_" + field] for k in CONTROLS]
                d = versions["share"][field]
                scale = 100 / a if field == "mean_jct_s" else 1.
                suffix = "_jct_pp" if field == "mean_jct_s" else "_queue_s"
                for name, value in zip(("rank", "retry", "allocate", "total"), (a-b, b-c, c-d, a-d)):
                    output[name + suffix] = value * scale
            if not isclose(output["total_jct_pp"], versions["share"]["mean_jct_gain_pct"], abs_tol=1e-10):
                raise ValueError("Gain decomposition failed")
            increments.append(output)
        yield dict(**group, pairs=len(increments), **{k: fmean(v[k] for v in increments) for k in increments[0]})


def load_cell(root, scenario, cpu, seed, policy):
    trace = {"dev": "philly", "helios4": "helios"}.get(scenario, scenario)
    filename, skip, rounds = TRACES[trace]
    factor = 4 if scenario == "helios4" else 1
    expected = COUNTS[trace]
    if scenario == "dev":
        skip, rounds, expected = 0, 1440, 794
        if policy in ("share", "host_rank"):
            path = root / "task3_1/runs" / f"r1440_c{cpu}_s{seed}_{policy}"
        else:
            path = root / "task3_2/runs" / f"r1440_c{cpu}_m62p5_s{seed}_{policy}"
    else:
        base = root / "task3_3"
        if factor == 4:
            base /= "pressure"
        path = base / "runs" / dirname(Cell(trace, cpu, seed, policy))
    run = load_run(path)
    m = run.manifest
    conditions = dict(cpu=cpu, seed=seed, policy=policy, skip_rounds=skip, rounds=ceil(rounds / factor),
                      ram=62.5, percent=50, supply=1.1, input_map="cards", overhead="arena")
    if scenario != "dev":
        conditions.update(trace_type=trace, trace_filename=filename)
    if (any(m[k] != v for k, v in conditions.items()) or len(run.jobs) != expected
            or m.get("arrival_factor", 1) != factor):
        raise ValueError(f"Unexpected scenario metadata or job count in {path}")
    return run


def analyze(root):
    for scenario in ("dev", *TRACES, "helios4"):
        for cpu in (3, 6):
            for seed in (range(2901, 2904) if scenario == "dev" else SEEDS):
                runs = {p: load_cell(root, scenario, cpu, seed, p) for p in POLICIES}
                yield from seed_rows(scenario, runs, cross=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT.parent)
    parser.add_argument("--out", type=Path, default=DEFAULT / "scenarios")
    args = parser.parse_args()
    records = list(analyze(args.results))
    rows = [r for r in records if r["factor"] != "request_pressure"]
    crossed = [r for r in records if r["factor"] == "request_pressure"]
    slices = list(summarize(rows))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "by_seed.csv", rows)
    write_csv(args.out / "slices.csv", slices)
    write_csv(args.out / "cross_by_seed.csv", crossed)
    write_csv(args.out / "crossed.csv", list(summarize(crossed)))
    write_csv(args.out / "steps.csv", list(breakdown(records, ("scenario", "cpu", "factor", "level"))))
    print(len(rows), "paired seed rows,", len(slices), "one-factor comparisons")


if __name__ == "__main__":
    main()
