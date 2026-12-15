"""Task 3.6. Compare all drained jobs and resample paired workload windows."""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import INPUTS, check_pair, load_run, signature
from task3_1_audit import require
from task3_2_validate import code
from task3_3_analysis import aggregate, describe, draws, execution_stats
from task3_3_load import write_csv
from task3_4_analysis import scopes
from task3_5_analysis import compare_group
import task3_6_matrix as matrix


TARGET = 20.
GROUP = ("scenario", "cpu", "scope")
TIMES = ("mean_jct", "p95_jct", "mean_queue", "p95_queue")
COMPARISONS = (("joint_retry", "share"), ("recover", "share"), ("preview", "share"),
               ("recover", "joint_retry"), ("preview", "joint_retry"), ("preview", "recover"))


def occupancy(path, rounds, capacity):
    """Submission period only. Counts assigned GPUs, including reconfiguration."""
    cards = full = 0
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        for t in range(rounds):
            row = json.loads(stream.readline())
            used = sum(n[1] for job in row["running"] for n in job["nodes"])
            require(row["round"] == t and 0 <= used <= capacity, f"{path.name}: invalid GPU ledger")
            cards += used
            full += used == capacity
    return dict(assigned_gpu_pct=100 * cards / (rounds * capacity),
                full_rounds=full, full_rounds_pct=100 * full / rounds)


def load_runs(base):
    freeze = digest(base / "freeze.json")
    plan = read_json(base / "freeze.json")
    require(plan["capacity"] == matrix.CAPACITY and plan["cells"] == len(matrix.CELLS)
            and plan["primary"]["strict_goal_pct"] == TARGET, "Analysis and frozen design disagree")
    expected = {matrix.folder(base, cell) for cell in matrix.CELLS}
    require({p for p in (base / "runs").iterdir() if p.is_dir()} == expected,
            "Missing or unexpected Task 3.6 replay directories")
    runs = []
    for cell in matrix.CELLS:
        path = matrix.folder(base, cell)
        run = load_run(path)
        m = run.manifest
        directory = matrix.inputs(base, cell)
        meta = plan["inputs"][directory.name]
        require(signature(m, cell._fields) == tuple(cell) and m["freeze_sha256"] == freeze
                and read_json(directory / "meta.json") == meta and meta["jobs"] == len(run.jobs) == matrix.JOBS
                and all(meta[k] == m[k] for k in ("scenario", "seed", "rounds", "trace_sha256", "topology_sha256")),
                f"{path.name}: unexpected inputs or replay")
        require(m["task36_sha256"] == code("task3_6_run") and m["matrix36_sha256"] == code("task3_6_matrix"),
                f"{path.name}: changed launcher or matrix")
        policy = read_json(path / "policy.json")
        for k in ("retry", "allocation", "protection"):
            run.metrics[k] = policy.get(k, {})
        times = read_json(path / "schedule.json")["durations_s"]
        require(len(times) == run.metrics["rounds"] and all(isfinite(t) and t >= 0 for t in times)
                and isclose(sum(times), run.metrics["schedule_total_wall_s"], abs_tol=1e-6),
                f"{path.name}: inconsistent scheduler durations")
        run.metrics.update(schedule_mean_wall_s=fmean(times),
                           schedule_p95_wall_s=sorted(times)[ceil(.95 * len(times)) - 1],
                           **occupancy(path, m["rounds"], matrix.CAPACITY))
        runs.append(run)
    return runs


def validate(runs):
    groups = defaultdict(dict)
    seen, fixed = set(), {}
    for run in runs:
        m = run.manifest
        cell = matrix.Cell(*signature(m, matrix.Cell._fields))
        require(cell not in seen and m["execution_policy"] == "share", f"{run.name}: duplicate or wrong executor")
        seen.add(cell)
        group = groups[cell.scenario, cell.cpu, cell.seed]
        if group:
            check_pair(run, next(iter(group.values())))
        else:
            jobs = {j: signature(r, INPUTS) for j, r in run.jobs.items()}
            key = cell.scenario, cell.seed
            data = (run.origin, m["rounds"], m["trace_sha256"], jobs)
            require(fixed.setdefault(key, data) == data, f"{key}: input changed across budgets")
        group[cell.policy] = run
    require(seen == set(matrix.CELLS), "Missing or unexpected cells in the full matrix")
    return groups


@lru_cache(maxsize=16)
def weights(n):
    """Row zero uses each window once. Other rows use the same paired draws as Task 3.3."""
    if n < 5:
        return np.ones((1, n), dtype=np.int32)
    return np.array([[1] * n] + [[draw.count(i) for i in range(n)] for draw in draws(n)], dtype=np.int32)


def distribution(blocks, w):
    """Recompute the pooled mean and nearest-rank P95 after drawing whole windows."""
    sizes = np.array([len(b) for b in blocks])
    support, index = np.unique(np.concatenate(blocks), return_inverse=True)
    freq = np.zeros((len(blocks), len(support)), dtype=np.int32)
    np.add.at(freq, (np.repeat(np.arange(len(blocks)), sizes), index), 1)
    n = w @ sizes
    means = (w @ np.array([sum(b) for b in blocks])) / n
    cdf = w @ np.cumsum(freq, axis=1, dtype=np.int32)
    rank = (95 * n + 99) // 100
    p95 = support[np.argmax(cdf >= rank[:, None], axis=1)]
    return means, p95


def pooled(blocks):
    """Column 0 is JCT, column 1 is cumulative waiting. Keep pairing across policies."""
    jct, queue = zip(*blocks)
    w = weights(len(blocks))
    return dict(zip(TIMES, (*distribution(jct, w), *distribution(queue, w))))


def estimate(row, key, sample):
    valid = np.all(np.isfinite(sample[1:])) and len(sample) > 1
    lo, hi = np.sort(sample[1:])[[124, 4874]].tolist() if valid else (None, None)
    row[key] = float(sample[0]) if np.isfinite(sample[0]) else None
    row[key + "_lo95"], row[key + "_hi95"] = lo, hi


def summarize(rows, a, b):
    """The primary gain is a ratio of all-job means. Also retain the mean of window gains."""
    gains = [r["mean_jct_gain_pct"] for r in rows]
    n = sum(r["jobs"] for r in rows)
    slower = sum(r["slower_over_10pct"] for r in rows)
    info = dict(seeds="|".join(str(r["seed"]) for r in rows), pairs=len(rows), jobs=n,
                guarded_pairs=sum(r["guarded"] for r in rows),
                all_three_wins=sum(r["all_three_better"] for r in rows),
                target_hits=sum(x > TARGET for x in gains),
                target_no_regressions=sum(r["mean_jct_gain_pct"] > TARGET and r["p95_jct_reduction_s"] >= 0
                                          and r["mean_queue_reduction_s"] >= 0 for r in rows),
                min_mean_jct_gain_pct=min(gains), max_mean_jct_gain_pct=max(gains),
                slower_over_10pct=slower, share_slower_over_10pct=100 * slower / n)
    for label, metric in (("mean_jct", "mean_jct"), ("p95_jct", "p95_jct"), ("queue", "mean_queue")):
        deltas = [r[metric + "_reduction_s"] for r in rows]
        info[label + "_wins"] = sum(d > 0 for d in deltas)
        info[label + "_ties"] = deltas.count(0)
        info[label + "_losses"] = sum(d < 0 for d in deltas)
    for k in ("queued", "control_queued", "queue_worse"):
        info[k + "_pct"] = 100 * sum(r[k] for r in rows) / n
    # Recalculate the ratio on retained jobs instead of averaging percentages.
    saved = np.array([r["jobs"] * r["mean_jct_reduction_s"] for r in rows])
    total = np.array([r["jobs"] * r["control_mean_jct_s"] for r in rows])
    loo = 100 * (saved.sum() - saved) / (total.sum() - total) if len(rows) > 1 else []
    info["loo_min_mean_jct_gain_pct"] = min(loo, default=None)
    info["loo_max_mean_jct_gain_pct"] = max(loo, default=None)
    for k in TIMES:
        x, y = a[k], b[k]
        info[k + "_s"], info["control_" + k + "_s"] = float(x[0]), float(y[0])
        estimate(info, k + "_reduction_s", y - x)
        pct = np.divide(100 * (y - x), y, out=np.full(len(y), np.nan), where=y > 0)
        estimate(info, k + "_gain_pct", pct)
        values = [r[k + "_gain_pct"] for r in rows]
        info["seed_" + k + "_gain_pct"] = fmean(values) if None not in values else None
    for field in ("mean_initial_wait", "mean_resume_wait", "mean_run"):
        for k in (field + "_s", "control_" + field + "_s", field + "_reduction_s"):
            info[k] = sum(r[k] * r["jobs"] for r in rows) / n
    for k in ("makespan_s", "control_makespan_s", "makespan_gain_pct", "makespan_reduction_s"):
        info[k] = fmean(r[k] for r in rows)
    for k in ("max_queue_s", "control_max_queue_s"):
        info[k] = max(r[k] for r in rows)
    info["max_queue_reduction_s"] = info["control_max_queue_s"] - info["max_queue_s"]
    info["meets_target"] = info["mean_jct_gain_pct"] > TARGET
    lower = info["mean_jct_gain_pct_lo95"]
    info["lower95_exceeds_target"] = lower > TARGET if lower is not None else None
    info["target_and_no_regressions"] = (info["meets_target"] and info["p95_jct_reduction_s"] >= 0
                                         and info["mean_queue_reduction_s"] >= 0)
    return info


def summaries(pairs, observations):
    for labels, rows in aggregate(pairs, GROUP):
        cells = {signature(r, ("seed", "policy", "control")): r for r in rows}
        key = signature(labels, GROUP)
        blocks = observations[key]
        seeds = sorted(blocks)
        require(len(cells) == len(rows) == len(seeds) * len(COMPARISONS),
                f"{key}: incomplete or duplicate comparisons")
        if labels["scope"] == "all":
            require(set(seeds) == set(matrix.SEEDS), f"{key}: missing complete workload")
        pooled_by_policy = {p: pooled([blocks[s][p] for s in seeds]) for p in matrix.POLICIES}
        for policy, control in COMPARISONS:
            subset = [cells[s, policy, control] for s in seeds]
            stats = summarize(subset, pooled_by_policy[policy], pooled_by_policy[control])
            yield dict(**labels, policy=policy, control=control, **stats)


def analyze(runs):
    groups = validate(runs)
    run_rows, pairs, observations = [], [], defaultdict(dict)
    for (scenario, cpu, seed), group in sorted(groups.items()):
        labels = dict(scenario=scenario, cpu=cpu, seed=seed)
        ref = group["share"]
        n = ref.manifest["rounds"]
        cutoff = ref.origin + 300 * n
        for p in matrix.POLICIES:
            run = group[p]
            stats = execution_stats(run)
            for k in ("schedule_mean_wall_s", "schedule_p95_wall_s", "assigned_gpu_pct",
                      "full_rounds", "full_rounds_pct"):
                stats[k] = run.metrics[k]
            run_rows.append(dict(**labels, policy=p, submission_rounds=n,
                                 invalid_candidates=run.manifest["invalid_candidates"],
                                 **stats, **describe(run, sorted(ref.jobs), cutoff)))
        for scope, ids in scopes(ref.jobs):
            observations[scenario, cpu, scope][seed] = {
                p: tuple([r.jobs[j][k] for j in ids] for k in ("jct_s", "queue_s")) for p, r in group.items()}
            for d in compare_group(group, ids, cutoff):
                base = d["control_p95_queue_s"]
                d["p95_queue_gain_pct"] = 100 * d["p95_queue_reduction_s"] / base if base else None
                d["meets_target"] = d["mean_jct_gain_pct"] > TARGET
                pairs.append(dict(**labels, scope=scope, **d))
    summary = list(summaries(pairs, observations))
    meta = dict(runs=len(run_rows), groups=len(groups), seeds=sorted(matrix.SEEDS),
                comparisons=COMPARISONS, analyzer_sha256=code("task3_6_analysis"),
                scope="all follows every submission through drain. Widths and bands are initial requests. "
                      "A width absent from a window contributes no jobs. Scenario and CPU reuse the same windows.",
                aggregation="Pool job times within scenario, CPU and scope. P95 is nearest rank on pooled jobs. "
                            "Makespan and seed_* gains are means across windows. Wins and target_hits count windows. "
                            "loo_* omits each window in turn to assess sensitivity. Guarded replays stay in every "
                            "table. share_slower_over_10pct uses the row's control.",
                gain="100 * (control - policy) / control. Empty for zero baseline. Target is strictly greater "
                     "than 20 percent. No regressions means P95 JCT and mean cumulative queue both nonincreasing.",
                intervals="Resample paired workload windows with replacement 5000 times, RNG 3301, keeping all jobs "
                          "and recalculating pooled metrics. Nearest-rank 2.5% and 97.5%. Blank below five windows "
                          "or if any resample has an undefined percentage. Do not pool the same windows across scenarios.",
                occupancy="Assigned GPU-rounds divided by 320 times submission rounds. No hardware utilization data.")
    return dict(runs=run_rows, pairs=pairs, summary=summary), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    base = parser.parse_args().base
    tables, meta = analyze(load_runs(base))
    meta["freeze_sha256"] = digest(base / "freeze.json")
    primary = read_json(base / "freeze.json")["primary"]
    keys = ("scenario", "cpu", "policy", "control")
    meta["primary"], = (row for row in tables["summary"] if row["scope"] == "all"
                        and signature(row, keys) == signature(primary, keys))
    for name, rows in tables.items():
        write_csv(base / (name + ".csv"), rows)
    write_json(base / "analysis.json", meta)
    print("Paired", meta["runs"], "drained runs in", meta["groups"], "groups at", base)


if __name__ == "__main__":
    main()
