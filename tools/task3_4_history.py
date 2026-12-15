"""Trace observed GPU and speed recovery after Task 3.3 Philly Retry-only admissions.

Follow each accepted event from its scheduling round through job completion. The
first admission of each job/seed defines the direct cost cohort. No log records
an unchosen opportunity to upgrade, so no opportunity counts are inferred.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
from math import ceil, isfinite
from pathlib import Path
from statistics import fmean, median

try:
    from orjson import loads
except ImportError:
    from json import loads

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import check_pair
from task3_1_audit import require
from task3_3_load import write_csv
from task3_3_matrix import SEEDS
from task3_3_retry_cost import admissions
from task3_3_scenarios import load_cell

INTERVAL = 300
SUBSET = "shorter_queue_longer_jct"
OUT = ROOT / "results/task3_4/history"


def reference(job, host):
    """Requested GPU service capped by shared host supply at nominal per-GPU budgets."""
    gpu = job["input_iter"] * job["batch"] / job["reference_seconds"]
    supply = job["k_samples_per_s"] * host.fraction(job["template"], host.cpu, host.ram)
    require(0 < min(gpu, supply) and isfinite(gpu) and isfinite(supply), "Invalid reference")
    return dict(gpu_reference_sps=gpu, host_reference_sps=supply, target_sps=min(gpu, supply))


def tracking(e, job, host, ordinal):
    return dict(job=e["job"], admission_number=ordinal, round=e["round"], restart=e["restart"],
                requested=e["requested"], admitted_cards=e["allocated"], admitted_gpu=e["gpu"],
                template=job["template"], model_key=job["model_key"], **reference(job, host),
                first_active_delay_s=None, first_cards=None, first_gpu=None, first_speed_ratio=None,
                cards_recovery_s=None, speed_recovery_s=None, peak_cards=0, peak_speed_ratio=0.,
                final_cards=None, final_speed_ratio=None, post_run_s=0, below_cards_s=0,
                below_speed_s=0, post_changes=0, post_charge_s=0)


def observe(track, index, item, cards, charge):
    """Read committed placements, which can already differ from the retry trial at t=0."""
    elapsed = (index - track["round"]) * INTERVAL
    if elapsed < 0:
        return
    ratio = item["effective_samples_per_s"] / track["target_sps"]
    require(isfinite(ratio) and ratio > 0, "Invalid effective rate")
    if track["first_active_delay_s"] is None:
        track.update(first_active_delay_s=elapsed, first_cards=cards,
                     first_gpu=item["gpu"], first_speed_ratio=ratio)
    for name, recovered in (("cards", cards >= track["requested"]), ("speed", ratio >= 1 - 1e-10)):
        if not recovered:
            track[f"below_{name}_s"] += INTERVAL
        elif track[f"{name}_recovery_s"] is None:
            track[f"{name}_recovery_s"] = elapsed
    track["post_run_s"] += INTERVAL
    track["post_changes"] += item["changed"]
    track["post_charge_s"] += charge
    track["peak_cards"] = max(track["peak_cards"], cards)
    track["peak_speed_ratio"] = max(track["peak_speed_ratio"], ratio)
    track.update(final_cards=cards, final_speed_ratio=ratio)


@dataclass
class Ledger:
    run_s: int = 0
    changes: int = 0
    charge_s: int = 0
    first_charge_s: int = 0


def trace(run, stream, tracks):
    """Read one compressed log at a time. Count actual changed flags, including starts."""
    ledger = {key: Ledger() for key in run.jobs}
    count = 0
    for row in stream:
        require(row["round"] == count and row["interval_start_s"] == run.origin + INTERVAL * count,
                f"{run.name}: nonsequential clock")
        for item in row["running"]:
            key = item["job"]
            entry = ledger[key]
            watched = tracks.get(key)
            if watched or item["changed"]:
                cards = sum(node[1] for node in item["nodes"])
                charge = min(10 * cards, 40) if item["changed"] else 0
                if not entry.run_s:
                    entry.first_charge_s = charge
                entry.charge_s += charge
                entry.changes += item["changed"]
                if watched:
                    for track in watched:
                        observe(track, count, item, cards, charge)
            entry.run_s += INTERVAL
        count += 1
    require(count == run.metrics["rounds"], f"{run.name}: incomplete rounds")
    for key, entry in ledger.items():
        job = run.jobs[key]
        require(entry.run_s == job["jct_s"] - job["queue_s"] and entry.changes == job["changes"],
                f"{run.name} {key}: active time or changes differ")
    return ledger


def verified_files(root, run):
    """Require byte identity with the prior audited work and rate ledgers."""
    audit = read_json(root / "audit" / (run.name + ".json"))
    require(audit["run"] == run.name and not audit["budget_violations"] and not audit["rate_mismatches"],
            "Missing or unsuccessful source audit")
    folder = root / "runs" / run.name
    names = ["run.json", "jobs.json", "metrics.json", "rounds.jsonl.gz"]
    if run.manifest["policy"] == "retry_only":
        names.append("admissions.jsonl")
    hashes = {k: digest(folder / k) for k in names}
    require(all(audit["artifact_sha256"][k] == v for k, v in hashes.items()), f"{run.name}: changed logs")
    return hashes


def costs(job, entry):
    return dict(jct_s=job["jct_s"], queue_s=job["queue_s"], run_s=entry.run_s,
                changes=entry.changes, charge_s=entry.charge_s, first_charge_s=entry.first_charge_s,
                later_charge_s=entry.charge_s - entry.first_charge_s,
                run_less_charge_s=entry.run_s - entry.charge_s)


def pair(results, cpu, seed, catalog, hashes):
    root = results / "task3_3"
    retry, host = (load_cell(results, "philly", cpu, seed, policy) for policy in ("retry_only", "host_rank"))
    check_pair(retry, host)
    m = retry.manifest
    require(m["catalog_sha256"] == digest(CATALOG) and
            retry.manifest["execution_policy"] == host.manifest["execution_policy"] == "share",
            "Unexpected host template or execution policy")
    model = HostModel(catalog, "share", cpu, m["ram"], m["input_map"])
    tracks = defaultdict(list)
    for e in admissions(root / "runs" / retry.name / "admissions.jsonl", retry):
        key = e["job"]
        prior = tracks[key]
        require(not prior or e["round"] >= prior[-1]["round"], "Unordered retry events")
        prior.append(tracking(e, retry.jobs[key], model, len(prior) + 1))
    ledgers = []
    for run in (retry, host):
        hashes[run.name] = verified_files(root, run)
        with gzip.open(root / "runs" / run.name / "rounds.jsonl.gz", "rb") as stream:
            ledgers.append(trace(run, map(loads, stream), tracks if run is retry else {}))
        print(run.name, run.metrics["rounds"], "rounds traced", flush=True)
    events, jobs = [], []
    for key, job in retry.jobs.items():
        a = costs(job, ledgers[0][key])
        b = costs(host.jobs[key], ledgers[1][key])
        outcome = dict(cpu=cpu, seed=seed, job=key, direct=key in tracks,
                       shorter_queue_longer_jct=a["queue_s"] < b["queue_s"] and a["jct_s"] > b["jct_s"])
        for field in a:
            outcome["retry_" + field] = a[field]
            outcome["host_rank_" + field] = b[field]
            outcome["delta_" + field] = a[field] - b[field]
        jobs.append(outcome)
        for event in tracks.get(key, ()):
            elapsed = job["completion_time_s"] - run_time(retry, event["round"])
            require(0 < event["post_run_s"] <= elapsed, f"{retry.name} {key}: invalid follow-up")
            events.append(dict(outcome, **event, follow_up_s=elapsed,
                               post_wait_s=elapsed - event["post_run_s"]))
    return events, jobs


def run_time(run, index):
    return run.origin + index * INTERVAL


def recovery(rows):
    result = dict(n=len(rows), distinct_ids=len({r["job"] for r in rows}),
                  restarts=sum(r["restart"] for r in rows),
                  shorter_queue_longer_jct=sum(r[SUBSET] for r in rows))
    for kind in ("cards", "speed"):
        t = sorted(r[kind + "_recovery_s"] for r in rows if r[kind + "_recovery_s"] is not None)
        result.update({kind + "_recovered": len(t), kind + "_never": len(rows) - len(t),
                       kind + "_same_round": t.count(0),
                       kind + "_mean_s": fmean(t) if t else None,
                       kind + "_median_s": median(t) if t else None,
                       kind + "_p95_s": t[ceil(.95 * len(t)) - 1] if t else None})
    for label, cards, speed in (("both", True, True), ("cards_only", True, False),
                                ("speed_only", False, True), ("neither", False, False)):
        result[label] = sum((r["cards_recovery_s"] is not None) == cards and
                            (r["speed_recovery_s"] is not None) == speed for r in rows)
    for field in ("post_run_s", "below_cards_s", "below_speed_s", "post_wait_s", "post_changes", "post_charge_s"):
        result[field] = sum(r[field] for r in rows)
    return result


def summarize(events, jobs):
    first = [e for e in events if e["admission_number"] == 1]
    require(len(first) == sum(x["direct"] for x in jobs), "Job and admission groups differ")
    groups = dict(events=events, direct=first, shorter_queue_longer_jct=[r for r in first if r[SUBSET]])
    counts = [dict(group=name, **recovery(rows)) for name, rows in groups.items()]
    total = []
    fields = [k for k in jobs[0] if k.startswith(("retry_", "host_rank_", "delta_"))]
    for name in ("direct", SUBSET, "other", "all"):
        rows = [j for j in jobs if name == "all" or (name == SUBSET and j["direct"] and j[SUBSET])
                or (name in ("direct", "other") and j["direct"] == (name == "direct"))]
        sums = {k: sum(r[k] for r in rows) for k in fields}
        total.append(dict(group=name, jobs=len(rows), all_jobs=len(jobs),
                          shorter_queue_longer_jct=sum(r[SUBSET] for r in rows), **sums))
    return counts, total


def analyze(results, out):
    catalog = read_json(CATALOG)
    files, events, counts, totals = {}, [], [], []
    for cpu in (6, 3):
        jobs, admissions_all = [], []
        for seed in (*SEEDS, "total"):
            if seed == "total":
                a, j = admissions_all, jobs
            else:
                a, j = pair(results, cpu, seed, catalog, files)
                admissions_all.extend(a)
                jobs.extend(j)
            groups, costs_by_group = summarize(a, j)
            counts.extend(dict(cpu=cpu, seed=seed, **r) for r in groups)
            totals.extend(dict(cpu=cpu, seed=seed, **r) for r in costs_by_group)
        events.extend(admissions_all)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "admissions.csv", sorted(events, key=lambda r: (r["cpu"], r["seed"], r["round"], r["job"])))
    write_csv(out / "recovery.csv", counts)
    write_csv(out / "costs.csv", totals)
    write_json(out / "history.json", dict(
        trace="philly", policies=["retry_only", "host_rank"], seeds=SEEDS, cpu=[3, 6],
        interval_s=INTERVAL, accepted_events=len(events), catalog_sha256=digest(CATALOG),
        source_sha256=files, script_sha256=digest(Path(__file__)),
        notes=[
            "Each event starts at the accepted round, including that round, and ends at completion.",
            "Events can overlap. Direct job costs and the shorter-queue longer-JCT subset use first admissions.",
            "Recovery is first observed, not necessarily sustained. Blank means never observed before completion.",
            "Card target is the original requested count. Device type need not match.",
            "Speed target is min(requested GPU samples/s, nominal shared host samples/s).",
            "Speed uses logged effective samples/s before reconfiguration. Relative tolerance is 1e-10.",
            "Time to recovery includes waits. Mean, median and nearest-rank P95 include recovered cases only.",
            "Below-target seconds include only active intervals. Both means each target was reached at least once.",
            "Costs cover full job lifetimes. Deltas are Retry-only minus Host-Rank. Positive means longer.",
            "Charge is min(10 times committed cards, 40) seconds per changed interval including first deployment.",
            "Run less charge retains interval rounding. Charge differences are accounting, not causal JCT effects.",
            "Grouping is retrospective. The logs reveal no rejected or missed opportunities to restore service.",
        ]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    analyze(args.results, args.out)


if __name__ == "__main__":
    main()
