"""Paired whole-window estimates and overhead for Task 4.3 after ledger verification."""
import argparse
from collections import defaultdict
import csv
from math import fsum, isclose, isfinite
from pathlib import Path

import numpy as np

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_3_analysis import draws
from task3_3_load import write_csv
from task3_6_analysis import distribution, estimate
import task4_3_matrix as m


TARGETS = (20, 25, 30)
TIMES = ("mean_jct", "p95_jct", "mean_queue", "p95_queue")
PARTS = ("mean_initial_wait", "mean_resume_wait", "mean_run", "submission", "drain")


def pack(run):
    """Sorted job identity is paired by check_pair before calculating differences."""
    cutoff = run.manifest["rounds"]
    rows = []
    for _, job in sorted(run.jobs.items()):
        jct, wait = job["jct_s"], job["queue_s"]
        first = job["start_time_s"]-(job["completion_time_s"]-jct)
        submission = min(jct, (cutoff-job["arrive_round"])*300)
        require(0 <= first <= wait < jct and 0 < submission <= jct and job["remaining_iterations"] == 0,
                "Undrained job or invalid time components")
        rows.append((jct, wait, first, submission))
    return np.array(rows, dtype=np.float64)


def weights(n):
    """Overall estimate, individual windows and synchronized paired draws."""
    require(n > 0, "No windows")
    choices = draws(n) if n > 1 else ()
    return np.vstack([np.ones((1, n), dtype=np.int32), np.eye(n, dtype=np.int32),
                      np.asarray([[sample.count(i) for i in range(n)] for sample in choices],
                                 dtype=np.int32).reshape(-1, n)])


def sample(blocks, w):
    """Recompute percentiles on pooled jobs after drawing complete windows."""
    require(all(len(x) > 0 and x.shape[1] == 4 for x in blocks), "Empty or invalid window")
    out = {}
    for axis, metric in enumerate(("jct", "queue")):
        out["mean_"+metric], out["p95_"+metric] = distribution([x[:, axis] for x in blocks], w)
    counts = w @ np.array([len(x) for x in blocks])
    sums = w @ np.array([x.sum(axis=0) for x in blocks])
    out["mean_initial_wait"] = sums[:, 2]/counts
    out["mean_resume_wait"] = out["mean_queue"]-out["mean_initial_wait"]
    out["mean_run"] = out["mean_jct"]-out["mean_queue"]
    out["submission"] = sums[:, 3]/counts
    out["drain"] = out["mean_jct"]-out["submission"]
    return out


def gain(x, y):
    return np.divide(100*(y-x), y, out=np.full(len(y), np.nan), where=y > 0)


def point(labels, a, b, i, x, y):
    """A single window or the pooled point estimate, with two independent JCT decompositions."""
    require(x.shape == y.shape and len(x), "Unpaired jobs")
    active, control = float(x[:, 0].sum()), float(y[:, 0].sum())
    require(active.is_integer() and control.is_integer(), "Non-integral simulated seconds")
    out = dict(**labels, jobs=len(x), total=int(active), control_total=int(control))
    for key in (*TIMES, *PARTS):
        new, ref = float(a[key][i]), float(b[key][i])
        out[key+"_s"] = new
        out["control_"+key+"_s"] = ref
        out[key+"_saved_s"] = ref-new
        if key in TIMES:
            out[key+"_gain_pct"] = 100*(ref-new)/ref if ref else None
        else:
            out[key+"_pp"] = 100*(ref-new)/out["control_mean_jct_s"]
    out["mean_queue_pp"] = 100*out["mean_queue_saved_s"]/out["control_mean_jct_s"]
    for k, r in (("mean_queue", "mean_run"), ("submission", "drain")):
        require(isclose(out[k+"_pp"]+out[r+"_pp"], out["mean_jct_gain_pct"], abs_tol=1e-8),
                "JCT decomposition mismatch")
    require(isclose(out["mean_initial_wait_pp"]+out["mean_resume_wait_pp"], out["mean_queue_pp"],
                    abs_tol=1e-8), "Queue decomposition mismatch")
    delta = x[:, 0]-y[:, 0]
    out.update(faster=int(sum(delta < 0)), equal=int(sum(delta == 0)), slower=int(sum(delta > 0)),
               slower_over_10pct=int(sum(10*delta > y[:, 0])),
               queue_worse=int(sum(x[:, 1] > y[:, 1])),
               queued=int(sum(x[:, 1] > 0)), control_queued=int(sum(y[:, 1] > 0)))
    out["no_tail_or_queue_regression"] = out["p95_jct_saved_s"] >= 0 and out["mean_queue_saved_s"] >= 0
    for target in TARGETS:
        # Keep equality at an integer percentage out of a strict hit even for rounded means.
        out[f"over{target}"] = 100*(out["control_total"]-out["total"]) > target*out["control_total"]
    out.update(gain_pct=out["mean_jct_gain_pct"], saved_s=out["mean_jct_saved_s"])
    return out


def contrast(labels, seeds, new, ref, a, b):
    """Point estimates, per-window outcomes and robustness to omitting one window."""
    n = len(seeds)
    require(n == len(set(seeds)) == len(new) == len(ref), "Missing or duplicate matched windows")
    pairs = [point(dict(**labels, seed=seed), a, b, i+1, new[i], ref[i]) for i, seed in enumerate(seeds)]
    out = point(labels, a, b, 0, np.vstack(new), np.vstack(ref))
    out.update(windows=n, seeds="|".join(map(str, seeds)), bootstrap_draws=5000 if n > 1 else 0)
    # The first n+1 weighted rows are point estimates. Exclude the n window rows from intervals.
    keep = np.concatenate(([0], np.arange(n+1, len(a["mean_jct"]), dtype=int)))
    for k in TIMES:
        x, y = a[k][keep], b[k][keep]
        estimate(out, k+"_saved_s", y-x)
        estimate(out, k+"_gain_pct", gain(x, y))
        differences = [r[k+"_saved_s"] for r in pairs]
        out[k+"_wins"] = sum(v > 0 for v in differences)
        out[k+"_ties"] = differences.count(0)
        out[k+"_losses"] = sum(v < 0 for v in differences)
    for target in TARGETS:
        out[f"over{target}_hits"] = sum(r[f"over{target}"] for r in pairs)
        out[f"over{target}_no_regressions"] = sum(r[f"over{target}"] and r["no_tail_or_queue_regression"]
                                                  for r in pairs)
    gains = [r["mean_jct_gain_pct"] for r in pairs]
    out.update(min_mean_jct_gain_pct=min(gains), max_mean_jct_gain_pct=max(gains),
               median_window_gain_pct=float(np.median(gains)))
    x, y = (np.array([v[:, 0].sum() for v in blocks]) for blocks in (new, ref))
    loo = gain(x.sum()-x, y.sum()-y).tolist() if n > 1 else []
    out.update(loo_min_mean_jct_gain_pct=min(loo, default=None), loo_max_mean_jct_gain_pct=max(loo, default=None))
    out.update(gain_pct=out["mean_jct_gain_pct"], lo95=out["mean_jct_gain_pct_lo95"],
               hi95=out["mean_jct_gain_pct_hi95"], wins=out["mean_jct_wins"])
    out["positive_lower95"] = out["lo95"] > 0 if n > 1 else None
    for target in TARGETS:
        out[f"over{target}_all_windows"] = out[f"over{target}_hits"] == n
        out[f"over{target}_point_and_lower95"] = (out[f"over{target}"] and out["lo95"] > target
                                                   if n > 1 else None)
    return out, pairs


COUNTERS = ("rounds", "slot_decisions", "slot_quiet_rounds", "slot_charge_s", "slot_reconfig_s",
            "slot_searches", "slot_rhd_iterations", "slot_restart_commits", "slot_upgrade_commits",
            "slot_reconfigs", "slot_gpu_rounds", "slot_swap_skips", "fallback_gpu_rounds",
            "priority_batches", "priority_changed", "pressure_batches", "release_trials", "release_commits",
            "release_fallback", "release_replace", "release_cards", "release_preview_rejected",
            "release_time_rejected", "release_infeasible", "release_budget_spent", "pair_commits",
            "pair_htc", "pair_grow", "pair_swap")


def timing(path, run, audit, pins):
    """Match measured schedule durations to arrival and completion decisions."""
    stats = {key: int(audit.get(key) or 0) for key in COUNTERS}
    total, decisions = stats["rounds"], stats["slot_decisions"]
    require(total == run.metrics["rounds"] == decisions+stats["slot_quiet_rounds"] and decisions > 0,
            "Unmatched decision counters")
    scheduler = float(audit["scheduler_s"])
    host = float(audit.get("host_allocation_wall_s") or 0)
    require(isclose(scheduler, run.metrics["schedule_total_wall_s"], abs_tol=1e-6)
            and min(scheduler, host) >= 0 and isfinite(scheduler+host), "Invalid scheduling time")
    stats.update(scheduler_s=scheduler, host_allocation_wall_s=host)
    require("schedule.json" in pins, "Unsigned schedule timing")
    series = read_json(path/"schedule.json")["durations_s"]
    require(len(series) == total and all(isfinite(v) and v >= 0 for v in series)
            and isclose(fsum(series), scheduler, abs_tol=1e-6), "Invalid latency series")
    clock = {j["arrive_round"] for j in run.jobs.values()}
    for j in run.jobs.values():
        t = (j["completion_time_s"]-run.origin)/300
        require(t == int(t), "Non-integral completion interval")
        clock.add(int(t))
    require(len(clock) == decisions and min(clock) >= 0 and max(clock) < total, "Invalid decision clock")
    return stats, [series[i] for i in sorted(clock)]


def overhead(items):
    rows, latencies = zip(*items)
    info = {k: sum(r[k] for r in rows) for k in COUNTERS}
    scheduler = fsum(r["scheduler_s"] for r in rows)
    host = fsum(r["host_allocation_wall_s"] for r in rows)
    data = sorted(x for series in latencies for x in series)
    count = len(data)
    require(count == info["slot_decisions"] > 0, "Incomplete schedule timing")
    info.update(scheduler_s=scheduler, host_allocation_wall_s=host,
                mean_scheduler_and_quota_ms=1000*(scheduler+host)/info["rounds"],
                mean_scheduler_ms=1000*scheduler/info["rounds"], timed_decisions=count,
                mean_decision_ms=1000*fsum(data)/count, p95_decision_ms=1000*data[(95*count+99)//100-1])
    return info


def comparisons(plan):
    arms = plan["policies"]
    selected = plan["primary"]
    require(arms[:5] == ["share", "priority", "dynamic", "release", "joint"] and
            arms[5:] == ([] if plan["stage"] == "dev" else ["noise"]), "Unexpected policy matrix")
    pairs = [(p, "share") for p in arms[1:]] + [(p, "priority") for p in arms[2:]]
    if "noise" in arms:
        require(selected in arms[2:5], "Invalid noise control")
        pairs.append(("noise", selected))
    return pairs


def load(base, plan, audit):
    require(audit["complete_matrix"] and not audit["budget_violations"] and not audit["rate_mismatches"]
            and digest(base/"freeze.json") == audit["freeze_sha256"]
            and digest(base/"audit.csv") == audit["csv_sha256"], "Unverified matrix")
    with (base/"audit.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    details = {r["run"]: r for r in rows}
    paths = {c: m.folder(base, c) for c in m.cells(plan)}
    require(len(details) == len(rows) == len(paths) == plan["cells"] == audit["runs"]
            and details.keys() == audit["files"].keys() == {path.name for path in paths.values()}
            and len(paths) == len(plan["seeds"])*len(plan["policies"]), "Unexpected run coverage")
    runs, clocks = {}, {}
    for c, path in paths.items():
        pins = audit["files"][path.name]
        require({"jobs.json", "metrics.json", "run.json"} <= pins.keys() and
                all(digest(path/name) == sha for name, sha in pins.items()), "Changed replay "+path.name)
        run, info = load_run(path), details[path.name]
        require(all(run.manifest[k] == v and info[k] == str(v) for k, v in c._asdict().items())
                and (c.mix, c.load, c.cpu) == (30, 3, 6) and int(info["jobs"]) == len(run.jobs) == plan["jobs"]
                and run.manifest["freeze_sha256"] == digest(path.parent.parent/"freeze.json"),
                "Invalid replay identity")
        runs[c.policy, c.seed] = run
        clocks[c.policy, c.seed] = timing(path, run, info, pins)
    require(audit["jobs"] == sum(len(r.jobs) for r in runs.values())
            and audit["rounds"] == sum(r.metrics["rounds"] for r in runs.values()), "Wrong audit totals")
    for seed in plan["seeds"]:
        ref = runs["share", seed]
        for policy in plan["policies"]:
            run = runs[policy, seed]
            check_pair(run, ref)
            require(run.manifest["labels_sha256"] == ref.manifest["labels_sha256"], "Different labels")
    return runs, clocks


def summarize(plan, runs, clocks):
    seeds = plan["seeds"]
    labels = dict(stage=plan["stage"], mix=30, load=3, cpu=6)
    blocks, samples = {}, {}
    tables = defaultdict(list)
    w = weights(len(seeds))
    for p in plan["policies"]:
        blocks[p] = [pack(runs[p, s]) for s in seeds]
        values = samples[p] = sample(blocks[p], w)
        for i, s in enumerate(seeds, 1):
            record = runs[p, s]
            tables["runs"].append(dict(**labels, policy=p, seed=s, run=record.name, jobs=len(record.jobs),
                                        **{k+"_s": float(v[i]) for k, v in values.items()},
                                        **overhead([clocks[p, s]])))
        tables["actions"].append(dict(**labels, policy=p, windows=len(seeds), jobs=len(seeds)*plan["jobs"],
                                      **overhead([clocks[p, s] for s in seeds])))
    for p, ref in comparisons(plan):
        row, windows = contrast(dict(**labels, policy=p, control=ref), seeds, blocks[p], blocks[ref],
                                samples[p], samples[ref])
        tables["summary"].append(row)
        tables["pairs"].extend(windows)
    return tables


def analyze(base, arena=m.ARENA):
    plan = m.verify(base, arena)
    audit = read_json(base/"audit.json")
    tables = summarize(plan, *load(base, plan, audit))
    outputs = {}
    for name, rows in tables.items():
        path = base/(name+".csv")
        write_csv(path, rows)
        outputs[path.name] = digest(path)
    meta = dict(stage=plan["stage"], primary=plan["primary"], seeds=plan["seeds"],
                comparisons=comparisons(plan), runs=len(tables["runs"]), jobs=audit["jobs"],
                output_sha256=outputs, freeze_sha256=digest(base/"freeze.json"),
                audit_sha256=digest(base/"audit.json"), analyzer_sha256=digest(Path(__file__)),
                inherited_sha256={name: digest(Path(__file__).with_name(name+".py")) for name in
                                  ("task3_1_analysis", "task3_3_analysis", "task3_6_analysis", "task4_3_matrix")},
                estimand="All submitted jobs through drain within this batch. Positive saved time and gain "
                         "indicate improvement relative to the named control. P95 uses nearest rank.",
                intervals="5000 paired whole-window draws with replacement using RNG 3301. Nearest-rank "
                          "2.5 and 97.5 percentiles. Single-window or undefined intervals are blank. "
                          "Interpret descriptively, especially in small samples and reused traces.",
                robustness="Strict wins above 20, 25 and 30 percent require a larger all-job mean JCT gain. "
                           "No regression requires non-increasing P95 JCT and mean queue. LOO omits "
                           "each window once and recomputes the pooled ratio.",
                decomposition="Initial wait plus interrupted wait equals queue. Queue plus running equals JCT. "
                              "Submission plus drain also equals JCT. Contributions divide saved time by control JCT.",
                overhead="Wall times depend on machine and concurrency. Round means include quiet rounds. "
                         "Decision latency uses only arrival and completion rounds in digest-verified scheduling "
                         "samples and excludes the separately timed host allocator. Slot charges use simulated time.")
    write_json(base/"analysis.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=m.BASE)
    parser.add_argument("--arena", type=Path, default=m.ARENA)
    args = parser.parse_args()
    result = analyze(args.base.resolve(), args.arena.resolve())
    print(result["stage"], result["runs"], "audited replays,", len(result["seeds"]), "paired windows")
