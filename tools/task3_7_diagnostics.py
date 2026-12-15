"""Cross-check Task 3.7 against job ledgers and follow the same single-card cohort."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from math import isclose
from pathlib import Path
from statistics import fmean

import numpy as np

from task2_8_prepare import read_json, digest, write_json
from task3_1_analysis import load_run, check_pair, signature, INPUTS
from task3_1_audit import require
from task3_2_validate import code
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_6_analysis import weights
from task3_6_diagnostics import components, p95
from task3_7_matrix import BASE, folder, CELLS, SEEDS, MIXES, JOBS, POLICIES


def table(base, filename):
    with (base/filename).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def key(r):
    return int(r["mix"]), int(r["load"]), int(r["cpu"]), str(r["capped"]) == "True"


def intervals(rows, names):
    """Recompute ratios of sums on the same paired window draws as 3.7A."""
    ordered = sorted(rows, key=lambda r: int(r["seed"]))
    require(tuple(int(r["seed"]) for r in ordered) == SEEDS, "Missing service windows")
    w = weights(len(ordered))
    total = w @ np.array([float(r["baseline_s"]) for r in ordered])
    require(min(total) > 0, "No delivered work")
    result = {}
    for k in names:
        amounts = np.array([float(r[k+"_s"]) for r in ordered])
        gains = 100*(w @ amounts) / total
        low, high = np.sort(gains[1:])[[124, 4874]]
        result.update({k+"_pct": gains[0], k+"_lo95": low, k+"_hi95": high,
                       k+"_min": min(float(r[k+"_pct"]) for r in ordered),
                       k+"_max": max(float(r[k+"_pct"]) for r in ordered)})
    return result


def service(base):
    names = ("free", "paid", "safe", "paid_one", "pool_upper", "cpu_only", "ram_only", "joint_ceiling")
    groups = defaultdict(list)
    for r in table(base, "headroom_runs.csv"):
        if r["scope"] == "all":
            groups[key(dict(r, capped=False))[:3]].append(r)
    out = []
    for row in table(base, "headroom_summary.csv"):
        if row["scope"] != "all":
            continue
        mix, load, cpu, _ = key(dict(row, capped=False))
        data = intervals(groups[mix, load, cpu], names)
        require(all(isclose(data[k+"_pct"], float(row[k+"_pct"]), abs_tol=1e-8)
                    for k in names), "Headroom aggregate mismatch")
        out.append(dict(mix=mix, load=load, cpu=cpu, **data))
    require(len(out) == 12, "Incomplete headroom comparison")
    write_csv(base/"headroom_intervals.csv", out)


def cohort_exposure(run, path, ids, verified):
    log = path/"rounds.jsonl.gz"
    require(digest(log) == verified["artifact_sha256"][log.name], "Changed allocation history")
    expanded, tallies = set(), Counter()
    with gzip.open(log, "rb") as stream:
        for row in map(loads, stream):
            for item in row["running"]:
                if item["job"] not in ids:
                    continue
                cards = sum(a[1] for a in item["nodes"])
                tallies["active"] += 1
                tallies[item["gpu"]] += 1
                tallies["cards"] += cards
                tallies["expanded"] += cards > 1
                if cards > 1:
                    expanded.add(item["job"])
    tallies.update(jobs=len(ids), expanded_jobs=len(expanded),
                   jct=sum(run.jobs[k]["jct_s"] for k in ids),
                   wait=sum(run.jobs[k]["queue_s"] for k in ids))
    require(300*tallies["active"] == tallies["jct"] - tallies["wait"], "Cohort history mismatch")
    return tallies


def job_checks(base, audit):
    reference, groups = {}, defaultdict(list)
    fixed = {}
    audited = {r["run"]: r for r in audit["runs"]}
    all_jobs = {key(r): r for r in table(base, "summary.csv") if r["scope"] == "all"}
    ledger, times = defaultdict(list), defaultdict(list)
    exposure = defaultdict(Counter)
    # Include the same 48 initial one-card jobs from each block in all mix groups.
    order = sorted(CELLS, key=lambda c:(c.mix, c.load, c.cpu, c.capped, c.seed, c.policy=="preview"))
    for cell in order:
        path = folder(base, cell)
        raw = audited[path.name]
        for name in ("jobs.json", "run.json", "schedule.json", "metrics.json"):
            require(raw["artifact_sha256"][name] == digest(path/name), "Changed measurements")
        run = load_run(path)
        ledger[cell[:4], cell.policy].append(raw)
        times[cell[:4], cell.policy].extend(read_json(path/"schedule.json")["durations_s"])
        if cell.policy == "share":
            reference[cell[:5]] = run
            if cell.mix == min(MIXES) and cell.seed not in fixed:
                fixed[cell.seed] = {j: signature(r, INPUTS[1:]) for j, r in run.jobs.items()
                                    if r["requested_gpus"] == 1}
        if cell.load == 3 and cell.cpu == 6:
            exposure[cell.mix, cell.capped, cell.policy].update(cohort_exposure(run, path, fixed[cell.seed], raw))
        if cell.policy == "share":
            continue
        ctrl = reference[cell[:5]]
        check_pair(run, ctrl)
        tags = fixed[cell.seed]
        require(len(tags)*100 == JOBS*min(MIXES) and
                all(signature(ctrl.jobs[j], INPUTS[1:]) == v for j, v in tags.items()),
                "Cohort no longer receives the same inputs")
        for uid, job in run.jobs.items():
            pair = (job, ctrl.jobs[uid])
            for cohort in ("all", "fixed_single" if uid in tags else "other", job["template"], job["family"]):
                groups[cell[:4], cohort].append(pair)
    results = []
    for (k, cohort), pairs in sorted(groups.items()):
        mix, load, cpu, cap = k
        metrics = components(pairs)
        if cohort == "all":
            source = all_jobs[k]
            for name in ("jobs", "mean_jct_s", "p95_jct_s", "mean_queue_s", "p95_queue_s", "max_queue_s",
                         "slower_over_10pct", "queue_worse", "jct_pp"):
                if name == "queue_worse":
                    expected = float(source["queue_worse_pct"]) * len(pairs) / 100
                else:
                    expected = float(source["mean_jct_gain_pct" if name == "jct_pp" else name])
                require(isclose(expected, metrics[name], abs_tol=1e-8), f"Raw/summary mismatch at {k} {name}")
        ref = [r["jct_s"] for _, r in pairs]
        wait = [r["queue_s"] for _, r in pairs]
        results.append(dict(mix=mix, load=load, cpu=cpu, capped=cap, cohort=cohort, **metrics,
                            control_mean_jct_s=fmean(ref), control_p95_jct_s=p95(ref),
                            control_mean_queue_s=fmean(wait), p95_gain_pct=100*(1-metrics["p95_jct_s"]/p95(ref)),
                            wait_saving_s=fmean(wait)-metrics["mean_queue_s"]))
    write_csv(base/"cohorts.csv", results)
    follow = []
    for (mix, cap, p), r in sorted(exposure.items()):
        require(r["jobs"] == 384 and (not cap or not r["expanded"]), "Invalid fixed cohort")
        follow.append(dict(mix=mix, capped=cap, policy=p, jobs=r["jobs"], mean_jct_s=r["jct"]/r["jobs"],
                           mean_queue_s=r["wait"]/r["jobs"], expanded_jobs_pct=100*r["expanded_jobs"]/r["jobs"],
                           mean_assigned_cards=r["cards"]/r["active"], gpu_hours=r["cards"]/12,
                           **{g+"_active_pct": 100*r[g]/r["active"]
                              for g in ("a100", "a40", "v100", "a10", "expanded")}))
    write_csv(base/"fixed_single.csv", follow)
    budget = []
    for (k, p), rows in sorted(ledger.items()):
        mix, load, cpu, cap = k
        def amount(field):
            return sum(r["scopes"]["all"][field] for r in rows)
        wall = times[k, p]
        units = amount("job_rounds")
        equal = amount("normalized_equal_rate")
        budget.append(dict(mix=mix, load=load, cpu=cpu, capped=cap, policy=p,
                           active_job_rounds=units, cpu_changed_pct=100*amount("cpu_changed_job_rounds")/units,
                           ram_changed_pct=100*amount("ram_changed_job_rounds")/units,
                           normalized_rate_gain_pct=100*(amount("normalized_rate")/equal-1),
                           normalized_ram_pp=100*amount("normalized_ram_delta")/equal,
                           fallback_gpu_rounds_pct=100*sum(r["cards_by_lookup"].get("native_fallback", 0)
                                                         for r in rows)/amount("gpu_rounds"),
                           mean_schedule_ms=fmean(wall)*1000, p95_schedule_ms=p95(wall)*1000))
    write_csv(base/"budgets.csv", budget)
    return len(all_jobs)


def main(base):
    audit = read_json(base/"audit.json")
    headroom = read_json(base/"headroom.json")
    a = read_json(base/"analysis.json")
    require(headroom["audit_sha256"] == a["audit_sha256"] == digest(base/"audit.json") and
            audit["freeze_sha256"] == digest(base/"freeze.json") == a["freeze_sha256"] == headroom["freeze_sha256"]
            and audit["complete_matrix"] and headroom["runs"] == 96, "Unmatched audit")
    service(base)
    n = job_checks(base, audit)
    require(n == 16, "Missing aggregate groups")
    write_json(base/"checks.json", dict(pairs=n, previews=headroom["runs"], source_sha256=code("task3_7_diagnostics"),
               files={p.name: digest(p) for p in sorted(base.glob("*.csv"))},
               scope="Original jobs and clocks, cumulative waits and tail rank, fixed 30% single-card cohort, "
                     "host and schedule statistics, whole-window intervals for service ratios. Exploratory only."))
    print("Cross-checked", n, "groups and all 12 service estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    main(parser.parse_args().base)
