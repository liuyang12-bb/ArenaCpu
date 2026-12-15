"""Task 3.9. Paired replay metrics and job-level tail and reconfiguration diagnostics."""
import argparse
from collections import Counter, defaultdict
import gzip
from math import isclose
from pathlib import Path

import numpy as np

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import INPUTS, load_run, signature
from task3_1_audit import require
from task3_2_validate import code
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_6_analysis import TARGET, estimate, weights
from task3_7_matrix import CAPACITY, JOBS
from task3_8_holdout import SEEDS as RECHECK_SEEDS
import task3_8_analysis as prior
import task3_9_matrix as matrix


THRESHOLDS = (10, 50, 100)
COMPARISONS = (("native", "share"), ("target", "share"), ("free", "share"),
               ("native", "free"), ("target", "free"), ("target", "native"))
PRIMARY = dict(mix=90, load=3, cpu=6, policy="native", control="share", strict_goal_pct=TARGET)


def check_group(labels, by_seed, seeds):
    require(set(by_seed) == set(seeds), "Missing or extra windows")
    for seed, group in by_seed.items():
        require(set(group) == set(matrix.POLICIES), "Unpaired policy")
        ref = group["share"]
        for policy, run in group.items():
            require(signature(run.manifest, (*prior.AXES, "seed", "policy")) ==
                    (*signature(labels, prior.AXES), seed, policy), "Replay identity mismatch")
            require(signature(run.manifest, prior.PAIRED_INPUTS) == signature(ref.manifest, prior.PAIRED_INPUTS)
                    and run.manifest["rounds"] == ref.manifest["rounds"] and run.origin == ref.origin
                    and run.jobs.keys() == ref.jobs.keys(), "Unmatched submission window")
            require(all(signature(job, INPUTS) == signature(ref.jobs[j], INPUTS) for j, job in run.jobs.items()),
                    "Mismatched paired job inputs")


def load_runs(base):
    plan = read_json(base/"freeze.json")
    audit = read_json(base/"audit.json")
    require(all(plan["primary"][k] == v for k, v in PRIMARY.items()) and audit["complete_matrix"]
            and not audit.get("budget_violations") and not audit.get("rate_mismatches")
            and audit["freeze_sha256"] == digest(base/"freeze.json"), "Wrong design or stale audit")
    seeds = tuple(plan["seeds"])
    require(seeds in (matrix.SEEDS, RECHECK_SEEDS), "Unknown or mixed window cohort")
    cells = matrix.cells(seeds)
    require(plan["policies"] == list(matrix.POLICIES) and plan["mixes"] == list(matrix.MIXES)
            and plan["cells"] == len(cells)
            and plan["controls_sha256"] == digest(base/"holdout"/"freeze.json"), "Changed paired design")
    targets = {cell: matrix.folder(base, cell) for cell in cells}
    files = audit["files"]
    require(len(files) == len(targets) == len(cells)
            and set(files) == {path.name for path in targets.values()}, "Audit does not cover all replays")
    groups = defaultdict(lambda: defaultdict(dict))
    for cell, path in targets.items():
        for key in prior.FILES:
            require(digest(path/key) == files[path.name][key], f"{path.name}: {key} changed after audit")
        run = load_run(path)
        m = run.manifest
        require(signature(m, cell._fields) == tuple(cell) and not m.get("capped", False)
                and m["freeze_sha256"] == digest(path.parent.parent/"freeze.json")
                and m.get("origin", run.origin) == run.origin and len(run.jobs) == JOBS,
                f"{path.name}: unexpected replay")
        with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
            account(run, map(loads, stream), CAPACITY)
        groups[cell[:3]][cell.seed][cell.policy] = run
    require(set(groups) == {(mix, 3, 6) for mix in matrix.MIXES}, "Wrong scenario set")
    return seeds, groups


def account(run, rows, capacity):
    """Reuse the placement ledger and split initial startup from later charged changes."""
    counts, seconds, startup = Counter(), Counter(), {}

    def observe():
        for row in rows:
            for entry in row["running"]:
                uid = entry["job"]
                require(uid in startup or entry["changed"], f"{uid}: missing initial placement charge")
                if entry["changed"]:
                    cards = sum(node[1] for node in entry["nodes"])
                    delay = min(40, 10 * cards)
                    startup.setdefault(uid, delay)
                    seconds[uid] += delay
                    counts[uid] += 1
            yield row

    run.metrics["placements"] = prior.exposure(run, observe(), capacity)
    for uid, job in run.jobs.items():
        require(job["changes"] == counts[uid] > 0, f"{uid}: inconsistent change count")
        job.update(charge_s=seconds[uid], startup_s=startup[uid])
    if "charge_s" in run.metrics:
        require(run.metrics["charge_s"] == sum(seconds.values()), f"{run.name}: inconsistent charge total")


def percentile(values, pct):
    """Nearest rank, including for a one-job cohort."""
    return sorted(values)[(pct * len(values) + 99) // 100 - 1]


def levels(jobs):
    """Absolute outcomes for a single policy, over jobs pooled through drain."""
    n = len(jobs)
    later = [j["changes"] - 1 for j in jobs]
    n_later = sum(later)
    startup = sum(j["startup_s"] for j in jobs)
    charge = sum(j["charge_s"] for j in jobs)
    slowdown = [j["jct_s"] / max(300, j["reference_seconds"]) for j in jobs]
    return dict(total_queue_s=sum(j["queue_s"] for j in jobs),
                p95_slowdown=percentile(slowdown, 95), p99_slowdown=percentile(slowdown, 99),
                max_slowdown=max(slowdown), changes=n+n_later, mean_changes=(n+n_later)/n,
                reconfigs=n_later, mean_reconfigs=n_later/n, p95_reconfigs=percentile(later, 95),
                max_reconfigs=max(later), charge_s=charge, mean_charge_s=charge/n,
                startup_charge_s=startup, reconfig_charge_s=charge-startup,
                mean_reconfig_charge_s=(charge-startup)/n)


def fairness(records):
    """Each triple contains the seed and the two outcomes of the same submitted job."""
    new, ref = ([t[i] for t in records] for i in (1, 2))
    ratios = [x["jct_s"]/y["jct_s"] for _, x, y in records]
    high = max(ratios)
    seed, x, y = records[ratios.index(high)]
    result = levels(new)
    result.update({"control_"+k: v for k, v in levels(ref).items()})
    result.update(p95_jct_ratio=percentile(ratios, 95), p99_jct_ratio=percentile(ratios, 99),
                  max_jct_ratio=high, worst_seed=seed, worst_job=x["job"], worst_family=x["family"],
                  worst_requested_gpus=x["requested_gpus"], worst_template=x["template"],
                  worst_jct_s=x["jct_s"], worst_control_jct_s=y["jct_s"],
                  total_queue_reduction_s=result["control_total_queue_s"]-result["total_queue_s"])
    for threshold in THRESHOLDS:
        count = sum(100 * a["jct_s"] > (100+threshold) * b["jct_s"] for _, a, b in records)
        key = f"slower_over_{threshold}pct"
        result[key] = count
        result["share_"+key] = 100*count/len(records)
    return result


def intervals(result, rows):
    """Pair entire windows. The denominator of a harm share is the resampled job count."""
    w = weights(len(rows))
    n = w @ np.array([r["jobs"] for r in rows])
    estimate(result, "total_queue_reduction_s", w @ np.array([r["total_queue_reduction_s"] for r in rows]))
    for threshold in THRESHOLDS:
        key = f"slower_over_{threshold}pct"
        counts = w @ np.array([r[key] for r in rows])
        estimate(result, "share_"+key, 100*counts/n)
    for key, label in (("reconfigs", "mean_reconfigs_reduction"), ("charge_s", "mean_charge_reduction_s"),
                       ("reconfig_charge_s", "mean_reconfig_charge_reduction_s")):
        saved = [r["control_"+key]-r[key] for r in rows]
        estimate(result, label, (w @ np.array(saved))/n)


def analyze_group(labels, by_seed, comparisons=COMPARISONS):
    """A job alias may repeat across windows. Pair by seed first, then by alias."""
    seeds = sorted(by_seed)
    groups = [by_seed[s] for s in seeds]
    memberships = [prior.partition(g["share"].jobs) for g in groups]
    summary, pairs, records = [], [], []
    totals = Counter()
    for seed, group in zip(seeds, groups, strict=True):
        for policy, run in group.items():
            totals[policy] += run.metrics["placements"]["all"]["jct_s"]
            row = prior.run_stats(run, labels, policy, seed)
            row.update(levels(list(run.jobs.values())))
            records.append(row)
    contributions = {}
    needed = {p for pair in comparisons for p in pair}
    for scope in prior.SCOPES:
        samples = {p: prior.sample_policy([g[p] for g in groups], memberships, scope) for p in needed}
        for policy, control in comparisons:
            fields = dict(**labels, scope=scope, policy=policy, control=control)
            rows, pooled = [], []
            for seed, group, members in zip(seeds, groups, memberships, strict=True):
                new, ref, ids = group[policy], group[control], members[scope]
                outcomes = [(seed, new.jobs[j], ref.jobs[j]) for j in ids]
                pooled.extend(outcomes)
                row = dict(**fields, seed=seed, **prior.compare_window(new, ref, ids, scope))
                row.update(fairness(outcomes))
                rows.append(row)
            pairs.extend(rows)
            result = prior.aggregate(rows, samples[policy], samples[control], totals[control])
            result.update(fairness(pooled))
            intervals(result, rows)
            summary.append(dict(**fields, **result))
            contributions[scope, policy, control] = result["contribution_pp"]
    for policy, control in comparisons:
        for axis in prior.PARTITIONS:
            value = sum(contributions[scope, policy, control] for scope in axis)
            require(isclose(value, contributions["all", policy, control], abs_tol=1e-8),
                    "Group contributions do not sum to all-job gain")
    return dict(runs=records, pairs=pairs, summary=summary)


def analyze(base):
    tables = defaultdict(list)
    seeds, groups = load_runs(base)
    for setting, by_seed in sorted(groups.items()):
        labels = dict(zip(prior.AXES, setting, strict=True))
        check_group(labels, by_seed, seeds)
        for name, rows in analyze_group(labels, by_seed).items():
            tables[name].extend(rows)
    fields = (*prior.AXES, "scope", "policy", "control")
    key = signature(dict(PRIMARY, scope="all"), fields)
    main, = [r for r in tables["summary"] if signature(r, fields) == key]
    for name, rows in tables.items():
        write_csv(base/(name+".csv"), rows)
    meta = dict(sample="recheck" if seeds == RECHECK_SEEDS else "holdout", primary=main,
                seeds=list(seeds), comparisons=COMPARISONS, runs=len(tables["runs"]),
                freeze_sha256=digest(base/"freeze.json"), audit_sha256=digest(base/"audit.json"),
                modules={m: code(m) for m in ("task3_9_analysis", "task3_8_analysis", "task3_6_analysis")},
                output_sha256={n+".csv": digest(base/(n+".csv")) for n in tables},
                gain="100 times (control minus policy) divided by control. Pool all jobs through drain. "
                     "Queue includes initial and later waits. GPU hours count all assigned slots. "
                     "Group contributions use the named control's all-job JCT as denominator. "
                     "Each of request width, family and host template separately partitions all jobs.",
                fairness="JCT ratio is policy JCT divided by the same job's control JCT. Harm shares count "
                         "strictly greater than 1.1, 1.5 and 2 over all paired jobs in the scope. "
                         "Worst identifies a maximum ratio, breaking ties by ascending seed then alias. "
                         "Absolute slowdown is JCT / max(300 s, reference_seconds), where reference_seconds "
                         "is the requested GPU service estimate. Elastic allocations can yield values below 1.",
                charges="Changes count all logged placement charges including the initial one per job. "
                        "Reconfigs exclude this initial placement. Each charge is min(40, 10 * assigned GPUs) "
                        "simulated job seconds, already included in JCT. Mean charges are per submitted job. "
                        "Counts follow each policy's charged events. Uncharged layout changes are excluded.",
                intervals="Resample whole paired windows 5000 times with replacement, RNG 3301. "
                          "Recompute pooled mean, nearest-rank P95, GPU hours, harm shares and cost deltas. "
                          "Report nearest-rank 2.5 and 97.5 percentiles. Ratios with zero denominators "
                          "and intervals containing undefined draws are blank. Job tail ratios and "
                          "normalized slowdown percentiles are descriptive.")
    write_json(base/"analysis.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    args = parser.parse_args()
    meta = analyze(args.base)
    print(meta["sample"], meta["runs"], "audited replays across", len(meta["seeds"]), "paired windows")


if __name__ == "__main__":
    main()
