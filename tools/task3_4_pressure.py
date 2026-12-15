"""Locate additional waiting time in the checked 8x Helios small-job replays.

Differences are policy minus control in simulated seconds. Positive differences
are costs. Each of the 256 jobs repeats under the same five labels per policy.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import fmean

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_analysis import INPUTS, check_pair, load_run, signature
from task3_1_audit import require
from task3_2_validate import hashes
from task3_3_analysis import POLICIES, aggregate
from task3_3_load import write_csv
from task3_3_matrix import Cell, dirname
from task3_3_small import SEEDS
from task3_3_small_checked import DEFAULT


OUT = ROOT / "results/task3_4/pressure"
STEPS = (("rank", "host_rank", "share"), ("retry", "retry_only", "host_rank"),
         ("allocate", "joint_retry", "retry_only"), ("total", "joint_retry", "share"))
KEY = ("step", "policy", "control")
METRICS = ("queue_s", "initial_s", "resume_s", "submission_s", "drain_s", "run_s", "jct_s")
INTERVAL, ROUNDS, GPUS = 300, 35, 320


def events(path, name):
    with gzip.open(path / (name + ".jsonl.gz"), "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def inspect(path, run, ledger):
    """Reconstruct both partitions of the same waits from committed snapshots."""
    waits = {j: Counter() for j in run.jobs}
    timeline, layouts, started = [], [], {}
    for t, r in enumerate(events(path, "rounds")):
        now = run.origin + t * INTERVAL
        require((r["round"], r["interval_start_s"]) == (t, now), "Clock mismatch")
        pending = set(r["pending"])
        layout = {x["job"]: (x["gpu"], tuple(sorted((n[0], n[1]) for n in x["nodes"])))
                  for x in r["running"]}
        alive = {j for j, x in run.jobs.items() if x["arrive_round"] <= t and now < x["completion_time_s"]}
        require(len(layout) == len(r["running"]) and len(pending) == len(r["pending"])
                and not pending.intersection(layout) and pending.union(layout) == alive, "Invalid job census")
        for j in pending:
            waits[j]["resume_s" if j in started else "initial_s"] += INTERVAL
            waits[j]["submission_s" if t < ROUNDS else "drain_s"] += INTERVAL
        cards, excess = 0, 0
        for j, (_, nodes) in layout.items():
            started.setdefault(j, now)
            count = sum(n for _, n in nodes)
            cards += count
            excess += max(0, count - run.jobs[j]["requested_gpus"])
        require(cards <= GPUS, "GPU capacity exceeded")
        timeline.append(dict(round=t, pending=len(pending), running=len(layout), started=len(started),
                             cards=cards, cards_above_request=excess))
        layouts.append(layout)
    require(len(timeline) == run.metrics["rounds"] == ledger["rounds"]
            and sum(r["pending"] for r in timeline) == ledger["queued_job_rounds"], "Audit mismatch")
    for j, w in waits.items():
        r = run.jobs[j]
        require(started[j] == r["start_time_s"] and
                w["initial_s"] + w["resume_s"] == r["queue_s"] == w["submission_s"] + w["drain_s"],
                f"Wait mismatch for {j}")
        w.update(queue_s=r["queue_s"], jct_s=r["jct_s"], run_s=r["jct_s"] - r["queue_s"])
    return waits, timeline, layouts


def ranking(path, seed, timelines, layouts):
    """The Arena index in a Host-Rank log is a local alternative on that same state."""
    rows = list(events(path, "decisions"))
    stats = read_json(path / "policy.json")
    first = next(t["round"] for t in timelines["host_rank"] if t["pending"])
    split = next(i for i, (a, b) in enumerate(zip(layouts["host_rank"], layouts["share"])) if a != b)
    changed = [r for r in rows if r["selected"] != r["arena"]]
    choice = changed[0]
    require(choice["kind"] == "upgrade" and choice["selected"] is not None,
            "Unexpected first differing choice in the frozen Host-Rank replay")
    result = dict(seed=seed, first_queue_round=first, first_layout_diff_round=split,
                  first_changed_round=choice["round"], arena_target=choice["candidates"][choice["arena"]][0],
                  selected_target=choice["candidates"][choice["selected"]][0])
    for key in ("arena", "selected"):
        _, gain, score = choice["candidates"][choice[key]]
        result[key + "_gpu_gain"] = gain
        result[key + "_predicted_progress_gain_s"] = score
    # Several changes may be committed in one round, including more than one
    # for a single job. Keep the actual ending configurations separate.
    share, ranked = (layouts[p][split] for p in ("share", "host_rank"))
    changed_jobs = sorted(j for j in share.keys() | ranked.keys() if share.get(j) != ranked.get(j))
    result["first_layout_changed_jobs"] = "|".join(changed_jobs)
    for policy, view in (("share", share), ("host_rank", ranked)):
        result[policy + "_placements"] = "|".join(
            f"{view[j][0]}:{sum(n for _, n in view[j][1])}" if j in view else "absent" for j in changed_jobs)
    for kind, field in (("arrival", "arrival_multiple"), ("upgrade", "upgrade_with_options")):
        options = [r for r in rows if r["kind"] == kind]
        changes = [r for r in changed if r["kind"] == kind]
        counter = "arrival_changed" if kind == "arrival" else "upgrade_changed_target"
        require(len(options) == stats[field] and len(changes) == stats[counter]
                and all(r["selected"] is not None for r in options), "Decision trace mismatch")
        for label, lo, hi in (("pre", 0, first), ("queued_period", first, ROUNDS), ("drain", ROUNDS, len(layouts["host_rank"]))):
            result[f"{label}_{kind}_logged"] = sum(lo <= r["round"] < hi for r in options)
            result[f"{label}_{kind}_changed"] = sum(lo <= r["round"] < hi for r in changes)
    return result


def differences(seed, jobs, waits):
    for j, x in jobs.items():
        parts = Counter()
        for step, policy, control in STEPS:
            a, b = waits[policy][j], waits[control][j]
            delta = {k: a[k] - b[k] for k in METRICS}
            if step == "total":
                require(dict(parts) == delta, "Incremental effects fail to sum")
            else:
                parts.update(delta)
            yield dict(step=step, policy=policy, control=control, seed=seed, job=j, model=x["model_key"],
                       family=x["family"], requested_gpus=x["requested_gpus"], arrive_round=x["arrive_round"],
                       arrival_fifth=x["arrive_round"] // 7 + 1, **delta)


def stats(rows):
    queue = [r["queue_s"] for r in rows]
    return dict(job_pairs=len(rows), distinct_jobs=len({r["job"] for r in rows}),
                longer_wait=sum(v > 0 for v in queue), shorter_wait=sum(v < 0 for v in queue),
                longer_wait_and_jct=sum(r["queue_s"] > 0 and r["jct_s"] > 0 for r in rows),
                gross_extra_wait_s=sum(max(0, v) for v in queue), saved_wait_s=sum(max(0, -v) for v in queue),
                net_extra_wait_s=sum(queue), **{"mean_delta_" + k: fmean(r[k] for r in rows) for k in METRICS})


def summarize(rows):
    by_seed, by_job, slices = [], [], []
    for key, group in aggregate(rows, KEY):
        total = stats(group)
        for seed, records in aggregate(group, ("seed",)):
            by_seed.append(dict(**key, **seed, **stats(records)))
        for info, records in aggregate(group, ("job", "model", "requested_gpus", "arrive_round")):
            require([r["seed"] for r in records] == list(SEEDS), "Mismatched job or label set")
            by_job.append(dict(**key, **info, **stats(records),
                               delta_queue_by_seed_s="|".join(str(r["queue_s"]) for r in records),
                               delta_jct_by_seed_s="|".join(str(r["jct_s"]) for r in records)))
        for factor in ("all", "arrival_fifth", "arrive_round", "requested_gpus", "family"):
            for label, subset in aggregate(group, () if factor == "all" else (factor,)):
                effect = stats(subset)
                net, gross = total["net_extra_wait_s"], total["gross_extra_wait_s"]
                slices.append(dict(**key, factor=factor, level=label.get(factor, "all"), **effect,
                                   net_share_pct=100 * effect["net_extra_wait_s"] / net if net else None,
                                   gross_share_pct=100 * effect["gross_extra_wait_s"] / gross if gross else None))
    return dict(by_seed=by_seed, by_job=by_job, slices=slices)


def analyze(root):
    audit = read_json(root / "audit.json")
    records = {r["run"]: r for r in audit["runs"]}
    require((audit["arrival_factor"], audit["cluster_gpus"], audit["submission_rounds"]) == (8, GPUS, ROUNDS)
            and len(records) == len(audit["runs"]) == len(SEEDS) * len(POLICIES), "Unexpected checked input")
    rows, timeline, decisions = [], [], []
    inputs = tuple(k for k in INPUTS if k != "template")
    previous = None
    for seed in SEEDS:
        waits, traces, layouts, group = {}, {}, {}, {}
        for policy in POLICIES:
            path = root / "runs" / dirname(Cell("helios", 6, seed, policy))
            run = load_run(path)
            m, rec = run.manifest, records[run.name]
            require((m["policy"], m["seed"], m["cpu"], m["trace_type"], m["arrival_factor"], len(run.jobs))
                    == (policy, seed, 6, "helios", 8, 256) and not rec["budget_violations"] and not rec["rate_mismatches"]
                    and hashes(path, "retry" in policy) == rec["artifact_sha256"]
                    and digest(path / "rejections.json") == rec["rejection_log_sha256"], "Audit or artifact mismatch")
            if group:
                check_pair(run, group["share"])
            group[policy] = run
            waits[policy], traces[policy], layouts[policy] = inspect(path, run, rec)
            timeline.extend(dict(seed=seed, policy=policy, **r) for r in traces[policy])
        jobs = group["share"].jobs
        workload = {j: signature(x, inputs) for j, x in jobs.items()}
        require(previous is None or workload == previous, "Different trace jobs across seeds")
        previous = workload
        decisions.append(ranking(root / "runs" / group["host_rank"].name, seed, traces, layouts))
        rows.extend(differences(seed, jobs, waits))
    return dict(**summarize(rows), timeline=timeline, decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT / "x8")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    tables = analyze(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.out / (name + ".csv"), rows)
    write_json(args.out / "analysis.json", dict(
        audit_sha256=digest(args.source / "audit.json"), seeds=list(SEEDS), jobs=256, submission_rounds=ROUNDS,
        differences="Policy minus control in simulated seconds. Positive means longer. Mean deltas use one row "
                    "per job and label. Counts and cumulative seconds sum across seeds. No new arrivals in drain.",
        partitions="Initial + resume and submission + drain each equal total wait. Fifth 1 covers rounds 0-6 "
                   "and fifth 5 covers 28-34. By-job lists follow ascending seed order. Net shares can be "
                   "negative or exceed 100 percent when savings offset losses. Gross shares ignore savings.",
        ranking="Zero-based rounds. Pre ends before first Host-Rank pending snapshot. Queued period spans that "
                "snapshot through round 34. Arrivals log multi-option choices. Upgrades log steps with candidates. "
                "The logged Arena alternative uses the current Host-Rank state. Predicted gains use seconds "
                "of reference service over one round. First divergent placements report GPU type and count "
                "after the full round in changed-job order. A single decision's causal effect is unknown."))
    print({name: len(rows) for name, rows in tables.items()})


if __name__ == "__main__":
    main()
