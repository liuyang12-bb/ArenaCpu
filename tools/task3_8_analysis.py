"""Replay-level and job-cohort diagnostics for matched, drained Task 3.8 policies."""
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
from task3_3_analysis import compare, describe
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_6_analysis import TARGET, estimate, pooled, summarize, weights
from task3_7_analysis import resources, share_effect
import task3_7_matrix as prior
import task3_8_matrix as matrix

PARTITIONS = (("1", "2", "4"), ("moe", "bert", "wide_resnet"),
              ("low_sensitivity", "cpu_sensitive", "cpu_cache_sensitive"))
SCOPES = ("all", *(name for axis in PARTITIONS for name in axis))


PAIRED_INPUTS = ("trace_sha256", "topology_sha256", "labels_sha256")
CONTROLS = ("share", "preview")
FILES = ("jobs.json", "run.json", "metrics.json", "rounds.jsonl.gz")
AXES = ("mix", "load", "cpu")


def comparisons(policies):
    """Use the exact paired control as every denominator, including ablations."""
    ablations = [p for p in policies if p not in (*CONTROLS, "joint")]
    return (("joint", "share"), ("joint", "preview"), ("preview", "share"),
            *(("joint", p) for p in ablations), *((p, "share") for p in ablations))


def selected(base, archive):
    targets = {c: matrix.folder(base, c) for c in matrix.CELLS}
    needed = {c[:-1] for c in matrix.CELLS}
    require(len(targets) == len(matrix.CELLS) == len(needed)*len(matrix.POLICIES)
            and set(targets) == {matrix.Cell(*k, p) for k in needed for p in matrix.POLICIES},
            "Missing or duplicate planned policy")
    for k in needed:
        for p in CONTROLS:
            old = prior.Cell(*k[:3], False, k[3], p)
            targets[matrix.Cell(*k, p)] = prior.folder(archive, old)
    return targets


def indexed_files(base, archive, targets):
    audit = read_json(base/"audit.json")
    plan = read_json(base/"freeze.json")
    require(audit["complete_matrix"] and not audit["budget_violations"] and not audit["rate_mismatches"]
            and audit["runs"] == len(matrix.CELLS) == plan["cells"]
            and audit["freeze_sha256"] == digest(base/"freeze.json")
            and audit["archive_freeze_sha256"] == digest(archive/"freeze.json") == plan["previous_freeze_sha256"]
            and audit["archive_audit_sha256"] == digest(archive/"audit.json") == plan["previous_audit_sha256"]
            and plan["primary"]["strict_goal_pct"] == TARGET, "Incomplete audit or changed protocol")
    files = audit["files"]
    require(len(files) == len(targets) and set(files) == {path.name for path in targets.values()},
            "Audit is missing replays")
    controls = {p.name for c, p in targets.items() if c.policy in CONTROLS}
    require(set(plan["controls"]) == controls and all(plan["controls"][k] == files[k] for k in controls),
            "Archive control files changed")
    return files


def partition(jobs):
    """Cohorts use immutable job inputs. Each of the three partitions covers all jobs."""
    members = defaultdict(list)
    for uid, job in sorted(jobs.items()):
        for label in ("all", str(job["requested_gpus"]), job["family"], job["template"]):
            members[label].append(uid)
    require(set(members) == set(SCOPES), "Unexpected or missing workload stratum")
    return members


def exposure(run, rows, capacity):
    """Tally committed placements, including the drain. Submission pressure excludes the drain."""
    members = partition(run.jobs)
    jobs = {j: Counter(jobs=1, jct_s=r["jct_s"], queue_s=r["queue_s"]) for j, r in run.jobs.items()}
    submitted = run.manifest["rounds"]
    n = full = assigned = 0
    for row in rows:
        require(row["round"] == n, "Missing or reordered round")
        used = 0
        for item in row["running"]:
            uid = item["job"]
            cards = sum(host[1] for host in item["nodes"])
            width = run.jobs[uid]["requested_gpus"]
            used += cards
            job = jobs[uid]
            job["active"] += 1
            job["gpu_rounds"] += cards
            job[item["gpu"]] += 1
            job["limited"] += item["effective_samples_per_s"] + 1e-9 < item["gpu_samples_per_s"]
            if cards > width:
                job["expanded_jobs"] = 1
                job["expanded"] += 1
                job["extra_cards"] += cards-width
        require(0 <= used <= capacity, "GPU budget exceeded")
        if n < submitted:
            assigned += used
            full += used == capacity
        n += 1
    require(n == run.metrics["rounds"] and submitted <= n, "Incomplete placement history")
    require(all(r["active"]*300 == r["jct_s"]-r["queue_s"] for r in jobs.values()), "Active time mismatch")
    counts = defaultdict(Counter)
    for scope, ids in members.items():
        for uid in ids:
            counts[scope].update(jobs[uid])
    total = counts["all"]
    require(total["gpu_rounds"] == sum(run.metrics["gpu_rounds_by_lookup"].values()), "GPU hours mismatch")
    total.update(submission_rounds=submitted, capacity_rounds=submitted*capacity, assigned=assigned, full=full)
    return dict(counts)


def compare_window(new, ref, ids, scope):
    cutoff = ref.origin + 300*ref.manifest["rounds"]
    row = compare(new, ref, ids, cutoff)
    q = row["control_p95_queue_s"]
    row["p95_queue_gain_pct"] = 100*row["p95_queue_reduction_s"]/q if q else None
    x, y = (row[p+"mean_jct_s"]-row[p+"mean_queue_s"] for p in ("", "control_"))
    row.update(mean_run_s=x, control_mean_run_s=y, mean_run_reduction_s=y-x,
               guarded=bool(new.manifest.get("swap_exceptions") or ref.manifest.get("swap_exceptions")),
               queue_better_jct_worse=sum(new.jobs[j]["queue_s"] < ref.jobs[j]["queue_s"]
                                         and new.jobs[j]["jct_s"] > ref.jobs[j]["jct_s"] for j in ids))
    a, b = (r.metrics["placements"][scope] for r in (new, ref))
    row.update(**resources(a), **share_effect(a, b, ref.metrics["placements"]["all"]["jct_s"]))
    row.update({"control_"+k: v for k, v in resources(b).items()})
    row["mean_jct_gain_pct"] = 100*(b["jct_s"]-a["jct_s"])/b["jct_s"]
    row["meets_target"] = row["mean_jct_gain_pct"] > TARGET
    return row


def sample_policy(runs, members, scope):
    """Use identical window order and re-sampling indices across all policies."""
    blocks, totals, cards = [], Counter(), []
    for run, subsets in zip(runs, members, strict=True):
        ids = subsets[scope]
        blocks.append(tuple([run.jobs[j][k] for j in ids] for k in ("jct_s", "queue_s")))
        counts = run.metrics["placements"][scope]
        totals.update(counts)
        cards.append(counts["gpu_rounds"])
    return totals, pooled(blocks), weights(len(blocks)) @ np.array(cards)


def aggregate(rows, new, ref, denominator):
    """Infer differences against the named control, including paired GPU-hour savings."""
    a, x, extra = new
    b, y, base = ref
    stats = summarize(rows, x, y)
    stats.update(**resources(a), **share_effect(a, b, denominator))
    stats.update({"control_"+k: v for k, v in resources(b).items()})
    estimate(stats, "gpu_hours_saved_pct", 100*(base-extra)/base)
    for k in ("faster", "equal", "slower", "queue_better_jct_worse"):
        stats[k] = sum(r[k] for r in rows)
        stats[k+"_pct"] = 100*stats[k]/stats["jobs"]
    for name in ("submission", "drain"):
        k = name+"_reduction_s"
        stats[k] = sum(r[k]*r["jobs"] for r in rows)/stats["jobs"]
    for name in ("submission", "drain", "mean_queue", "mean_run"):
        stats[name+"_pp"] = 100*stats[name+"_reduction_s"]/stats["control_mean_jct_s"]
    for value in (stats["submission_pp"]+stats["drain_pp"], stats["mean_queue_pp"]+stats["mean_run_pp"],
                  100*stats["contribution_pp"]/stats["baseline_weight_pct"]):
        require(isclose(value, stats["mean_jct_gain_pct"], abs_tol=1e-8), "JCT decomposition mismatch")
    return stats


def load_runs(base, archive):
    targets = selected(base, archive)
    files = indexed_files(base, archive, targets)
    require({p for p in (base/"runs").iterdir() if p.is_dir()} ==
            {targets[c] for c in matrix.CELLS}, "Unexpected run directories")
    freezes = {p: digest(p/"freeze.json") for p in (base, archive)}
    groups = defaultdict(lambda: defaultdict(dict))
    for cell, path in targets.items():
        for name in FILES:
            require(digest(path/name) == files[path.name][name], f"{path.name}: changed {name} after audit")
        run = load_run(path)
        m = run.manifest
        source = archive if cell.policy in CONTROLS else base
        require(signature(m, cell._fields) == tuple(cell) and m["freeze_sha256"] == freezes[source]
                and not m.get("capped", False) and len(run.jobs) == prior.JOBS
                and m.get("origin", run.origin) == run.origin, f"{path.name}: unexpected replay")
        with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
            run.metrics["placements"] = exposure(run, map(loads, stream), prior.CAPACITY)
        groups[cell[:3]][cell.seed][cell.policy] = run
    return groups


def check_group(labels, by_seed, policies):
    require(set(by_seed) == set(prior.SEEDS), "Missing or extra windows")
    for seed, group in by_seed.items():
        require(set(group) == set(policies), "Unpaired policy")
        ref = group["share"]
        for policy, run in group.items():
            require(signature(run.manifest, (*AXES, "seed", "policy")) ==
                    (*signature(labels, AXES), seed, policy), "Replay identity mismatch")
            require(signature(run.manifest, PAIRED_INPUTS) == signature(ref.manifest, PAIRED_INPUTS)
                    and run.manifest["rounds"] == ref.manifest["rounds"]
                    and run.origin == ref.origin and run.jobs.keys() == ref.jobs.keys(), "Input window mismatch")
            require(all(signature(job, INPUTS) == signature(ref.jobs[j], INPUTS) for j, job in run.jobs.items()),
                    "Mismatched paired job inputs")


def run_stats(run, labels, policy, seed):
    n = run.manifest["rounds"]
    metrics = run.metrics
    raw = metrics["gpu_rounds_by_lookup"]
    return dict(**labels, policy=policy, seed=seed, run=run.name, submission_rounds=n,
                total_rounds=metrics["rounds"], wall_s=run.manifest.get("wall_seconds"),
                schedule_mean_wall_s=metrics.get("schedule_mean_wall_s"),
                schedule_total_wall_s=metrics.get("schedule_total_wall_s"),
                invalid_candidates=run.manifest.get("invalid_candidates"),
                fallback_gpu_rounds_pct=100*raw.get("native_fallback", 0)/sum(raw.values()),
                **describe(run, sorted(run.jobs), run.origin + 300*n), **resources(metrics["placements"]["all"]))


def analyze_group(labels, by_seed, policies, comparisons):
    """Pool by ordered window. Validate that every partition reconstructs the whole comparison."""
    summary, pairs, records = [], [], []
    seeds = sorted(by_seed)
    groups = [by_seed[s] for s in seeds]
    members = [partition(g["share"].jobs) for g in groups]
    totals = Counter()
    for seed, group in zip(seeds, groups):
        for policy in policies:
            run = group[policy]
            totals[policy] += run.metrics["placements"]["all"]["jct_s"]
            records.append(run_stats(run, labels, policy, seed))
    contributions = {}
    detail = tuple(pair for pair in comparisons if pair[0] == "joint" and pair[1] in CONTROLS)
    for scope in SCOPES:
        pairs_here = comparisons if scope == "all" else detail
        needed = {p for pair in pairs_here for p in pair}
        samples = {p: sample_policy([g[p] for g in groups], members, scope) for p in needed}
        for policy, control in pairs_here:
            fields = dict(**labels, scope=scope, policy=policy, control=control)
            rows = [dict(**fields, seed=s, **compare_window(g[policy], g[control], ids[scope], scope))
                    for s, g, ids in zip(seeds, groups, members, strict=True)]
            pairs.extend(rows)
            result = aggregate(rows, samples[policy], samples[control], totals[control])
            summary.append(dict(**fields, **result))
            contributions[scope, policy, control] = result["contribution_pp"]
    for policy, control in detail:
        for axis in PARTITIONS:
            value = sum(contributions[scope, policy, control] for scope in axis)
            require(isclose(value, contributions["all", policy, control], abs_tol=1e-8),
                    "Cohort contributions do not sum to all-job gain")
    return dict(runs=records, pairs=pairs, summary=summary)


def analyze(groups):
    expected = {cell[:3] for cell in matrix.CELLS}
    require(set(groups) == expected, "Missing or extra scenarios")
    policies = (*CONTROLS, *matrix.POLICIES)
    contrasts = comparisons(policies)
    tables = defaultdict(list)
    for setting in sorted(groups):
        labels = dict(zip(AXES, setting))
        check_group(labels, groups[setting], policies)
        result = analyze_group(labels, groups[setting], policies, contrasts)
        for name, rows in result.items():
            tables[name].extend(rows)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    parser.add_argument("--archive", type=Path, default=matrix.SOURCES)
    args = parser.parse_args()
    base = args.base
    tables = analyze(load_runs(base, args.archive))
    key = (*AXES, "scope", "policy", "control")
    primary = dict(read_json(base/"freeze.json")["primary"], scope="all")
    main_row, = [row for row in tables["summary"] if signature(row, key) == signature(primary, key)]
    meta = dict(primary=main_row, runs=len(matrix.CELLS), controls=len(tables["runs"])-len(matrix.CELLS),
                groups=len({c[:-1] for c in matrix.CELLS}), seeds=list(prior.SEEDS),
                freeze_sha256=digest(base/"freeze.json"), archive_freeze_sha256=digest(args.archive/"freeze.json"),
                audit_sha256=digest(base/"audit.json"), analyzer_sha256=code("task3_8_analysis"),
                bootstrap_sha256=code("task3_6_analysis"), comparisons=comparisons(matrix.POLICIES),
                coverage="The main comparisons against Share and Preview also include request width, model family "
                         "and host template. Each partition separately covers all jobs. Ablations use all jobs.",
                gain="100 times (control minus policy) divided by control. Means and P95 pool jobs through drain. "
                     "Wins count strictly improved windows. The share_slower_over_10pct denominator is all jobs "
                     "in the cohort and slowdown is relative to the row's named control.",
                intervals="Resample paired windows 5000 times with replacement, RNG 3301. Recompute pooled means "
                          "and nearest-rank P95. Report nearest-rank 2.5 and 97.5 percentiles. Undefined relative "
                          "gains on a zero denominator and intervals containing undefined values are blank.",
                accounting="Submission and drain reductions sum to the JCT change, as do queue and active-time "
                           "reductions. Cohort contributions use the full named control's total JCT. GPU hours and "
                           "expanded activity include drain. Submission occupancy counts assigned GPU slots only.")
    for name, rows in tables.items():
        write_csv(base/(name+".csv"), rows)
    write_json(base/"analysis.json", meta)
    print("Compared", meta["runs"], "new replays with", meta["controls"], "matched archive controls")


if __name__ == "__main__":
    main()
