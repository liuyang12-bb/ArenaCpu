"""Task 3.7A. Analyze the full paired matrix, assignment histories and growth controls."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import INPUTS, check_pair, load_run, signature
from task3_1_audit import require
from task3_2_validate import code
from task3_3_analysis import describe, execution_stats
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_5_analysis import compare_group
from task3_6_analysis import TARGET, estimate, pooled, summarize
import task3_7_matrix as matrix


def placement_counts(run, rows, capacity, capped):
    """Account by requested width. Occupancy stops at submission end, work continues to drain."""
    groups = defaultdict(Counter)
    active = Counter()
    expanded = set()
    submitted = run.manifest["rounds"]
    count = assigned = full = 0
    for key, job in run.jobs.items():
        width = job["requested_gpus"]
        require(width in (1, 2, 4), "Unexpected requested width")
        groups[str(width)].update({"jobs": 1, "jct_s": job["jct_s"], "queue_s": job["queue_s"],
                                   job["family"]: 1, "sensitive": job["template"] != "low_sensitivity"})
    for row in rows:
        require(row["round"] == count, "Out-of-order round")
        used = 0
        for entry in row["running"]:
            key = entry["job"]
            width = run.jobs[key]["requested_gpus"]
            part = groups[str(width)]
            cards = sum(n[1] for n in entry["nodes"])
            require(cards > 0 and (not capped or cards <= width), "Invalid or over-cap placement")
            used += cards
            active[key] += 1
            part["active"] += 1
            part["gpu_rounds"] += cards
            part[entry["gpu"]] += 1
            part["limited"] += entry["effective_samples_per_s"] + 1e-9 < entry["gpu_samples_per_s"]
            if cards > width:
                expanded.add(key)
                part["expanded"] += 1
                part["extra_cards"] += cards-width
        require(used <= capacity, "GPU budget exceeded")
        if count < submitted:
            full += used == capacity
            assigned += used
        count += 1
    require(count == run.metrics["rounds"] and count >= submitted, "Incomplete round history")
    for key, job in run.jobs.items():
        require(active[key] * 300 == job["jct_s"] - job["queue_s"], "Active time disagrees with JCT")
        groups[str(job["requested_gpus"])]["expanded_jobs"] += key in expanded
    total = sum(groups.values(), Counter())
    require(total["gpu_rounds"] == sum(run.metrics["gpu_rounds_by_lookup"].values()), "GPU time mismatch")
    total.update(submission_rounds=submitted, assigned=assigned, full=full, capacity_rounds=submitted*capacity)
    groups["all"] = total
    return dict(groups)


def resources(counts):
    """The denominator for each percentage is the total exposure for that cohort."""
    active = counts["active"]
    r = dict(gpu_hours=counts["gpu_rounds"]/12, mean_assigned_cards=counts["gpu_rounds"]/active,
             extra_gpu_hours=counts["extra_cards"]/12,
             expanded_jobs_pct=100*counts["expanded_jobs"]/counts["jobs"],
             expanded_active_pct=100*counts["expanded"]/active,
             submission_assigned_pct=(100*counts["assigned"]/counts["capacity_rounds"]
                                      if counts["capacity_rounds"] else None),
             submission_full_pct=100*counts["full"]/counts["submission_rounds"] if counts["submission_rounds"] else None)
    for k in ("a100", "v100", "a40", "a10", "limited"):
        r[k+"_active_pct"] = 100*counts[k]/active
    return r


def share_effect(a, b, denominator):
    """Weight reduction by the cohort's share of total baseline time."""
    require(a["jobs"] == b["jobs"] > 0 and denominator >= b["jct_s"] > 0, "Unmatched cohort")
    return dict(baseline_weight_pct=100*b["jct_s"]/denominator,
                contribution_pp=100*(b["jct_s"]-a["jct_s"])/denominator,
                gpu_hours_saved_pct=100*(b["gpu_rounds"]-a["gpu_rounds"])/b["gpu_rounds"])


def read_audit(base):
    plan = read_json(base/"freeze.json")
    freeze = digest(base/"freeze.json")
    audit = read_json(base/"audit.json")
    expected = {matrix.folder(base, c) for c in matrix.CELLS}
    require(plan["primary"]["strict_goal_pct"] == TARGET and plan["cells"] == len(matrix.CELLS)
            and plan["capacity"] == matrix.CAPACITY, "Analysis disagrees with frozen design")
    require(audit["complete_matrix"] and audit["freeze_sha256"] == freeze
            and not audit["budget_violations"] and not audit["rate_mismatches"]
            and not audit["capped_violations"], "Incomplete or stale audit")
    rows = {r["run"]: r for r in audit["runs"]}
    require(len(rows) == len(expected) == len(audit["runs"]) == len(matrix.CELLS)
            and set(rows) == {p.name for p in expected}
            and expected == {p for p in (base / "runs").iterdir() if p.is_dir()}, "Missing or duplicate replay")
    return plan, freeze, rows


def load_runs(base):
    plan, freeze, verified = read_audit(base)
    runs = {}
    for cell in matrix.CELLS:
        path = matrix.folder(base, cell)
        audit = verified[path.name]
        for name in ("run.json", "metrics.json", "jobs.json", "policy.json", "schedule.json", "rounds.jsonl.gz"):
            require(digest(path/name) == audit["artifact_sha256"][name], f"{path.name}: changed {name} after audit")
        run = load_run(path)
        m = run.manifest
        directory = matrix.inputs(base, cell)
        meta = plan["inputs"][directory.name]
        require(signature(m, cell._fields) == tuple(cell) and m["freeze_sha256"] == freeze
                and m["execution_policy"] == "share" and m["capped"] is cell.capped
                and read_json(directory/"meta.json") == meta and meta["jobs"] == len(run.jobs) == matrix.JOBS
                and all(meta[k] == m[k] for k in ("mix", "load", "seed", "rounds", "trace_sha256",
                                                  "topology_sha256", "labels_sha256")),
                f"{path.name}: unexpected conditions")
        require(m["task37_sha256"] == code("task3_7_run") and m["matrix37_sha256"] == code("task3_7_matrix"),
                f"{path.name}: changed code")
        policy = read_json(path/"policy.json")
        for k in ("retry", "allocation", "protection"):
            run.metrics[k] = policy.get(k, {})
        durations = read_json(path/"schedule.json")["durations_s"]
        require(len(durations) == run.metrics["rounds"] and all(isfinite(t) and t >= 0 for t in durations)
                and isclose(sum(durations), run.metrics["schedule_total_wall_s"], abs_tol=1e-6),
                f"{path.name}: inconsistent scheduler durations")
        with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
            counts = placement_counts(run, map(loads, stream), matrix.CAPACITY, cell.capped)
        total = counts["all"]
        require(total["gpu_rounds"] == audit["scopes"]["all"]["gpu_rounds"]
                and total["expanded_jobs"] == audit["expanded_jobs"]
                and total["expanded"] == audit["expanded_job_rounds"]
                and total["extra_cards"] == audit["expanded_gpu_rounds"], f"{path.name}: expansion audit mismatch")
        run.metrics.update(schedule_mean_wall_s=fmean(durations),
                           schedule_p95_wall_s=sorted(durations)[ceil(.95*len(durations))-1], placements=counts)
        runs[cell] = run
    return runs


def validate(runs):
    require(set(runs) == set(matrix.CELLS), "Missing or unexpected run")
    groups = defaultdict(dict)
    reference, fixed, across = {}, {}, {}
    immutable = ("model_key", "batch", "family", "input_iter", "template")
    workload = tuple(k for k in INPUTS if k != "arrive_round")
    for cell, run in runs.items():
        key = cell.mix, cell.load, cell.seed
        m = run.manifest
        require(cell.policy in ("preview", "share") and signature(m, cell._fields) == tuple(cell), "Unexpected cell")
        # Keep CPU allocation out of the input comparison only when moving between CPU budgets.
        ref = reference.setdefault(key, run)
        if m["cpu"] == ref.manifest["cpu"]:
            check_pair(run, ref)
        else:
            check_pair(replace(run, manifest=dict(m, cpu=ref.manifest["cpu"])), ref)
        if ref is run:
            jobs = {uid: signature(row, workload) for uid, row in run.jobs.items()}
            index = (cell.mix, cell.seed)
            require(fixed.setdefault(index, jobs) == jobs, "Job inputs changed across loads")
            common = {uid: (*signature(row, immutable), row["reference_device_key"].split("_")[1])
                      for uid, row in run.jobs.items()}
            require(across.setdefault(cell.seed, common) == common, "Base jobs changed across mixes")
        group = groups[cell[:-2]]
        group.setdefault(cell.seed, {})[cell.policy] = run
        widths = Counter(j["requested_gpus"] for j in run.jobs.values())
        require(widths[1]*100 == cell.mix*matrix.JOBS and set(widths) == {1, 2, 4}
                and sum(widths.values()) == matrix.JOBS, "Unexpected mix")
    for by_seed in groups.values():
        require(set(by_seed) == set(matrix.SEEDS)
                and all(set(g) == {"preview", "share"} for g in by_seed.values()), "Missing paired window")
    return groups


def scope_jobs(ref, scope):
    return [j for j, r in sorted(ref.jobs.items()) if scope == "all" or str(r["requested_gpus"]) == scope]


def compare_pair(group, scope):
    ref = group["share"]
    ids = scope_jobs(ref, scope)
    require(ids, "Missing requested width in a window")
    cutoff = ref.origin + 300 * ref.manifest["rounds"]
    record, = compare_group(group, ids, cutoff)
    denominator = record["control_p95_queue_s"]
    record["p95_queue_gain_pct"] = 100*record["p95_queue_reduction_s"]/denominator if denominator else None
    record["meets_target"] = record["mean_jct_gain_pct"] > TARGET
    a, b = (group[p].metrics["placements"][scope] for p in ("preview", "share"))
    record.update(**share_effect(a, b, ref.metrics["placements"]["all"]["jct_s"]), **resources(a))
    record.update({"control_"+k: v for k, v in resources(b).items()})
    return record


def pair_samples(groups, scope):
    """Synchronous whole-window draws for both policies and both growth modes."""
    result = {}
    for p in ("preview", "share"):
        blocks = []
        for group in groups:
            jobs = group[p].jobs
            ids = scope_jobs(group[p], scope)
            blocks.append(tuple([jobs[j][k] for j in ids] for k in ("jct_s", "queue_s")))
        result[p] = pooled(blocks)
    return result


def combine(rows, samples, counts, denominator):
    a, b = counts["preview"], counts["share"]
    stats = summarize(rows, samples["preview"], samples["share"])
    stats.update(**share_effect(a, b, denominator), **resources(a))
    stats.update({"control_"+k: v for k, v in resources(b).items()})
    for k in ("faster", "equal", "slower", "queue_better_jct_worse"):
        stats[k] = sum(r[k] for r in rows)
        stats[k+"_pct"] = 100*stats[k]/stats["jobs"]
    require(isclose(stats["mean_jct_gain_pct"]*stats["baseline_weight_pct"]/100,
                    stats["contribution_pp"], abs_tol=1e-8), "Inconsistent JCT weights")
    return stats


def interaction(free, capped):
    """Both arms change. A positive gap means allowing growth widened Preview's lead."""
    record = {}
    for k in ("mean_jct", "p95_jct", "mean_queue"):
        gains = []
        seconds = []
        for label, sample in (("free", free), ("capped", capped)):
            ref, new = sample["share"][k], sample["preview"][k]
            value = np.divide(100*(ref-new), ref, out=np.full(len(ref), np.nan), where=ref > 0)
            record[f"{label}_{k}_gain_pct"] = float(value[0]) if np.isfinite(value[0]) else None
            gains.append(value)
            seconds.append(ref-new)
        estimate(record, k+"_gap_pp", gains[0]-gains[1])
        estimate(record, k+"_savings_gap_s", seconds[0]-seconds[1])
    for p in ("preview", "share"):
        estimate(record, p+"_mean_jct_saving_s", capped[p]["mean_jct"]-free[p]["mean_jct"])
    return record


def analyze(runs):
    windows = validate(runs)
    summaries, pairs, widths, records = [], [], [], []
    compare_modes = defaultdict(dict)
    for setting, by_seed in sorted(windows.items()):
        labels = dict(zip(("mix", "load", "cpu", "capped"), setting))
        seeds = sorted(by_seed)
        groups = [by_seed[s] for s in seeds]
        totals = {}
        for policy in ("preview", "share"):
            totals[policy] = {}
            for seed, group in zip(seeds, groups):
                run = group[policy]
                n = run.manifest["rounds"]
                stats = execution_stats(run)
                for k in ("schedule_mean_wall_s", "schedule_p95_wall_s"):
                    stats[k] = run.metrics[k]
                for scope, counts in run.metrics["placements"].items():
                    totals[policy].setdefault(scope, Counter()).update(counts)
                records.append(dict(**labels, seed=seed, policy=policy, submission_rounds=n, **stats,
                                    invalid_candidates=run.manifest["invalid_candidates"],
                                    **describe(run, sorted(run.jobs), run.origin + 300*n),
                                    **resources(run.metrics["placements"]["all"])))
        denominator = totals["share"]["all"]["jct_s"]
        contributions = []
        for scope in ("all", "1", "2", "4"):
            rows = [dict(**labels, seed=seed, scope=scope, **compare_pair(by_seed[seed], scope)) for seed in seeds]
            pairs.extend(rows)
            samples = pair_samples(groups, scope)
            counts = {p: v[scope] for p, v in totals.items()}
            stats = combine(rows, samples, counts, denominator)
            summaries.append(dict(**labels, scope=scope, policy="preview", control="share", **stats))
            compare_modes[(*setting[:3], scope)][setting[3]] = samples
            if scope == "all":
                overall = stats["mean_jct_gain_pct"]
                continue
            contributions.append(stats["contribution_pp"])
            for policy, r in counts.items():
                record = dict(**labels, policy=policy, requested=int(scope), jobs=r["jobs"],
                              active_rounds=r["active"], baseline_weight_pct=stats["baseline_weight_pct"],
                              gain_pct=stats["mean_jct_gain_pct"] if policy == "preview" else 0.,
                              contribution_pp=stats["contribution_pp"] if policy == "preview" else 0.,
                              **resources(r))
                for k in ("bert", "moe", "wide_resnet", "sensitive"):
                    record[k+"_pct"] = 100*r[k]/r["jobs"]
                widths.append(record)
        require(isclose(sum(contributions), overall, abs_tol=1e-8), "Contributions disagree with all-job JCT")
    scaling = []
    for (mix, load, cpu, scope), modes in compare_modes.items():
        if True in modes:
            require(False in modes, "Capped mode requires paired free mode")
            scaling.append(dict(mix=mix, load=load, cpu=cpu, scope=scope,
                                **interaction(modes[False], modes[True])))
    return dict(runs=records, pairs=pairs, summary=summaries, widths=widths, scaling=scaling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    base = parser.parse_args().base
    tables = analyze(load_runs(base))
    fields = ("mix", "load", "cpu", "capped", "policy", "control")
    primary = read_json(base/"freeze.json")["primary"]
    row, = [r for r in tables["summary"] if r["scope"] == "all" and signature(r, fields) == signature(primary, fields)]
    meta = dict(primary=row, runs=len(tables["runs"]), groups=len(tables["runs"])//2, seeds=list(matrix.SEEDS),
                freeze_sha256=digest(base/"freeze.json"), audit_sha256=digest(base/"audit.json"),
                analyzer_sha256=code("task3_7_analysis"), bootstrap_sha256=code("task3_6_analysis"),
                scope="Each all-job comparison follows all submissions through drain. Width is the initial request. "
                      "Never pool jobs across mix, load, CPU or cap settings.",
                gain="100 times (Share minus Preview) divided by Share. Mean and P95 pool jobs. "
                     "Makespan and seed_* are averages across windows. Wins and target_hits count windows. "
                     "Strict goal above 20 percent. Guardrails require nonincreasing P95 JCT and mean waiting.",
                intervals="Bootstrap paired windows synchronously across both policies and both growth modes. "
                          "5000 draws with replacement, RNG 3301. Recompute pooled means and nearest-rank P95. "
                          "Use nearest-rank 2.5 and 97.5 percentiles. Leave relative gains blank on a zero control "
                          "and intervals blank if any draw has an undefined gain or fewer than five windows exist.",
                assignment="GPU hours and active fractions include drain. Expanded means above original requested width. "
                           "Submission occupancy covers assigned GPU rounds before drain and includes reconfiguration. "
                           "Width contributions in percentage points sum to all-job mean JCT gain.",
                scaling="Free minus capped policy gain, in percentage points or seconds. Each gain uses its own Share. "
                        "Within-policy saving is capped minus free mean JCT. Allowing growth also changes the "
                        "sequence of placements, releases and queue decisions.")
    for name, rows in tables.items():
        write_csv(base/(name+".csv"), rows)
    write_json(base/"analysis.json", meta)
    print("Compared", meta["groups"], "paired windows and", len(tables["scaling"]), "growth-mode contrasts")


if __name__ == "__main__":
    main()
