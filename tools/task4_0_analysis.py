"""Task 4.0. Compare paired whole windows and split submission occupancy from the drain."""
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
from task3_3_analysis import draws
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_6_analysis import TIMES, distribution, estimate
from task3_7_matrix import CAPACITY
import task3_8_analysis as prior
import task4_0_matrix as matrix


PHASES = ("submission", "drain")


def comparisons(policies):
    require("share" in policies and len(policies) == len(set(policies)) > 1, "Invalid policy set")
    return tuple((p, "share") for p in policies if p != "share") + tuple(
        (p, "native") for p in policies if "native" in policies and p not in ("native", "share"))


def account(run, rows, capacity):
    """Count assigned slots and live jobs in each 300-second interval. Omit terminal padding."""
    jobs = run.jobs
    submitted = run.manifest["rounds"]
    cutoff = run.origin + 300*submitted
    last = max(j["completion_time_s"] for j in jobs.values())
    stop = max(last, cutoff)
    counts = Counter(jobs=len(jobs), jct_s=sum(j["jct_s"] for j in jobs.values()),
                     queue_s=sum(j["queue_s"] for j in jobs.values()))
    active, pending, expanded = Counter(), Counter(), set()
    n = 0
    for i, row in enumerate(rows):
        n += 1
        t = run.origin + i*300
        require(row["round"] == i and row["interval_start_s"] == t, "Round clock mismatch")
        ready, running = row["pending"], row["running"]
        if t >= stop:
            require(not ready and not running, "Jobs after drain")
            continue
        phase = "submission" if i < submitted else "drain"
        seen = set(ready)
        require(len(seen) == len(ready), "Duplicate waiting job")
        pending.update(ready)
        used = 0
        for entry in running:
            uid = entry["job"]
            require(uid not in seen, "Duplicate active job")
            seen.add(uid)
            active[uid] += 1
            width = jobs[uid]["requested_gpus"]
            cards = sum(node[1] for node in entry["nodes"])
            used += cards
            counts[entry["gpu"]] += 1
            counts["limited"] += entry["effective_samples_per_s"]+1e-9 < entry["gpu_samples_per_s"]
            if cards > width:
                expanded.add(uid)
                counts["expanded"] += 1
                counts["extra_cards"] += cards-width
        require(0 <= used <= capacity and all(jobs[j]["arrive_round"] <= i and
                t < jobs[j]["completion_time_s"] for j in seen), "Invalid placement or lifetime")
        counts[phase+"_rounds"] += 1
        counts[phase+"_waiting"] += len(ready)
        counts[phase+"_running"] += len(running)
        counts[phase+"_gpu_rounds"] += used
        counts[phase+"_capacity"] += capacity
        if i < submitted:
            counts["full"] += used == capacity
    require(n == run.metrics["rounds"] and run.origin+300*n >= stop and submitted > 0, "Incomplete replay")
    require(all(300*pending[j] == job["queue_s"] and 300*(pending[j]+active[j]) == job["jct_s"]
                for j, job in jobs.items()), "Inconsistent job time")
    counts.update(active=sum(active.values()), expanded_jobs=len(expanded),
                  capacity_rounds=counts["submission_capacity"], assigned=counts["submission_gpu_rounds"],
                  gpu_rounds=sum(counts[p+"_gpu_rounds"] for p in PHASES))
    require(counts["gpu_rounds"] == sum(run.metrics["gpu_rounds_by_lookup"].values()), "GPU time mismatch")
    counts["submission_completed"] = sum(j["completion_time_s"] <= cutoff for j in jobs.values())
    counts["drain_completed"] = len(jobs)-counts["submission_completed"]
    run.metrics["placements"] = {"all": counts}
    return counts


def phases(counts):
    """Pool exposure over time, including idle intervals. Completion shares use all submitted jobs."""
    result = {}
    for prefix in PHASES:
        k = prefix+"_"
        n = counts[k+"rounds"]
        running, waiting = counts[k+"running"], counts[k+"waiting"]
        result[k+"rounds"] = n
        result[k+"mean_running"] = running/n if n else None
        result[k+"mean_waiting"] = waiting/n if n else None
        result[k+"mean_inflight"] = (running+waiting)/n if n else None
        result[k+"mean_jct_s"] = 300*(running+waiting)/counts["jobs"]
        result[k+"completed_pct"] = 100*counts[k+"completed"]/counts["jobs"]
        result[k+"gpu_hours"] = counts[k+"gpu_rounds"]/12
        result[k+"assigned_pct"] = 100*counts[k+"gpu_rounds"]/counts[k+"capacity"] if n else None
    return result


def load_runs(base, plan):
    audit = read_json(base/"audit.json")
    require(audit["complete_matrix"] and not audit.get("budget_violations") and not audit.get("rate_mismatches")
            and audit["freeze_sha256"] == digest(base/"freeze.json"), "Incomplete or stale audit")
    cells = matrix.cells(plan)
    paths = {c: matrix.folder(base, c) for c in cells}
    files = audit["files"]
    require(len(paths) == len(cells) == len(files)
            and set(files) == {p.name for p in paths.values()}, "Audit coverage mismatch")
    groups = defaultdict(lambda: defaultdict(dict))
    for c, path in paths.items():
        for name in prior.FILES:
            require(digest(path/name) == files[path.name][name], f"{path.name}: {name} changed after audit")
        run = load_run(path)
        m = run.manifest
        require(signature(m, c._fields) == tuple(c) and m["freeze_sha256"] == digest(path.parent.parent/"freeze.json")
                and m.get("origin", run.origin) == run.origin and len(run.jobs) == plan["jobs"],
                f"{path.name}: unexpected replay")
        with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
            account(run, map(loads, stream), plan.get("capacity", CAPACITY))
        groups[c[:3]][c.seed][c.policy] = run
    require({k[0] for k in groups} == set(plan["mixes"]), "Incomplete scenario matrix")
    return groups


def validate(by_seed, plan):
    require(sorted(by_seed) == sorted(plan["seeds"]), "Missing or duplicate windows")
    for group in by_seed.values():
        require(set(group) == set(plan["policies"]), "Unpaired policy")
        ref = group["share"]
        for run in group.values():
            require(signature(run.manifest, (*prior.PAIRED_INPUTS, "rounds")) ==
                    signature(ref.manifest, (*prior.PAIRED_INPUTS, "rounds"))
                    and run.origin == ref.origin and run.jobs.keys() == ref.jobs.keys()
                    and all(signature(job, INPUTS) == signature(ref.jobs[k], INPUTS) for k, job in run.jobs.items()),
                    "Unmatched job inputs or submission interval")


def sample(runs, w):
    """Use the same paired resampling indices also for the four-window descriptive analyses."""
    counts = [r.metrics["placements"]["all"] for r in runs]
    values = [distribution([[j[key] for j in run.jobs.values()] for run in runs], w)
              for key in ("jct_s", "queue_s")]
    return (sum(counts, Counter()), dict(zip(TIMES, (*values[0], *values[1]))),
            w @ np.array([c["gpu_rounds"] for c in counts]))


def augment(row, a, b):
    row.update(phases(a))
    row.update({"control_"+k: v for k, v in phases(b).items()})
    for p in PHASES:
        key = p+"_mean_jct_s"
        require(isclose(row["control_"+key]-row[key], row[p+"_reduction_s"], abs_tol=1e-8),
                "Residence time disagrees with the interval ledger")
        row[p+"_pp"] = 100*row[p+"_reduction_s"]/row["control_mean_jct_s"]
    for k in ("slower_over_10pct", "share_slower_over_10pct", "largest_slowdown_pct", "largest_slowdown_job",
              "queue_better_jct_worse", "queue_better_jct_worse_pct"):
        row.pop(k, None)
    row["exceeds_25pct"] = row["mean_jct_gain_pct"] > 25


def analyze_group(labels, by_seed, plan):
    validate(by_seed, plan)
    seeds, policies = sorted(by_seed), plan["policies"]
    n = len(seeds)
    w = np.array([[1]*n]+[[d.count(i) for i in range(n)] for d in draws(n)], dtype=np.int32)
    samples = {p: sample([by_seed[s][p] for s in seeds], w) for p in policies}
    runs, pairs, summary = [], [], []
    for seed in seeds:
        for policy in policies:
            run = by_seed[seed][policy]
            row = prior.run_stats(run, labels, policy, seed)
            row.update(phases(run.metrics["placements"]["all"]))
            runs.append(row)
    for policy, control in comparisons(policies):
        fields = dict(**labels, scope="all", policy=policy, control=control)
        rows = []
        for seed in seeds:
            new, ref = by_seed[seed][policy], by_seed[seed][control]
            rows.append(dict(**fields, seed=seed, **prior.compare_window(new, ref, sorted(ref.jobs), "all")))
        a, b = samples[policy], samples[control]
        result = prior.aggregate(rows, a, b, b[0]["jct_s"])
        augment(result, a[0], b[0])
        denominator = w @ np.array([r["control_mean_jct_s"]*r["jobs"] for r in rows])
        for phase in PHASES:
            saved = w @ np.array([r[phase+"_reduction_s"]*r["jobs"] for r in rows])
            estimate(result, phase+"_pp", 100*saved/denominator)
        for seed, row in zip(seeds, rows, strict=True):
            augment(row, *(by_seed[seed][p].metrics["placements"]["all"] for p in (policy, control)))
        pairs.extend(rows)
        summary.append(dict(**fields, descriptive_intervals=plan["stage"] != "test" or n < 5, **result))
    return dict(runs=runs, pairs=pairs, summary=summary)


def analyze(base):
    plan = read_json(base/"freeze.json")
    tables = defaultdict(list)
    for setting, windows in sorted(load_runs(base, plan).items()):
        labels = dict(stage=plan["stage"], **dict(zip(prior.AXES, setting, strict=True)))
        for key, rows in analyze_group(labels, windows, plan).items():
            tables[key].extend(rows)
    primary = dict(control="share", mix=plan["mixes"][0])
    primary.update(plan["primary"])
    criteria = [k for k in (*prior.AXES, "policy", "control") if k in primary]
    main, = [r for r in tables["summary"] if signature(r, criteria) == signature(primary, criteria)]
    for name, rows in tables.items():
        write_csv(base/(name+".csv"), rows)
    meta = dict(stage=plan["stage"], primary=main, seeds=plan["seeds"], runs=len(tables["runs"]),
                comparisons=comparisons(plan["policies"]), freeze_sha256=digest(base/"freeze.json"),
                audit_sha256=digest(base/"audit.json"), analyzer_sha256=code("task4_0_analysis"),
                output_sha256={n+".csv": digest(base/(n+".csv")) for n in tables},
                gain="100 times (control minus policy) divided by control. Pool all jobs through drain. "
                     "Queue includes later waiting. 20% and 25% flags are descriptive.",
                phases="Submission uses the frozen interval count. Drain ends at the last completion. "
                       "Mean inflight counts running plus waiting jobs per interval, weighted by phase duration. "
                       "Phase mean JCT is job residence within that phase divided by all submitted jobs. "
                       "Completion at the cutoff belongs to submission. Assignment is reserved GPU slots "
                       "over available slots, including reconfiguration. Empty phase averages are blank.",
                intervals="Bootstrap 5000 paired whole-window draws with replacement, RNG 3301. Recompute pooled "
                          "means, phase contributions and nearest-rank P95. Limits are nearest-rank 2.5 "
                          "and 97.5 percentiles. "
                          "Undefined ratios or intervals with any undefined draw are blank. Development "
                          "and stream intervals are descriptive only.")
    write_json(base/"analysis.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    result = analyze(parser.parse_args().base)
    print(result["stage"], result["runs"], "audited replays,", len(result["seeds"]), "paired windows")
