"""Read-only Task 4.16 audit. Recompute quotas, AP rates, queues, slots and clocks.

The event log records accepted initial placement changes, not the transient
candidate tables. Validate event invariants, not an unobserved counterfactual.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from math import isfinite, log
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task4_13_verify import best, close, tables
import task4_15_audit as old


FIELDS = (*old.FIELDS, "eligible", "mixed_model", "mixed_template", "grid_no_option_commits",
          "grid_no_option_calls", "high_cpu_gpu_rounds", "low_cpu_gpu_rounds", "placement_changes",
          "placement_up", "placement_down", "placement_same", "active_jobs", "dp_gain_nodes")


def node_budget(nodes, spread, flip):
    """Reconstruct physical tiers independently from the sorted topology."""
    require(type(spread) is int and 0 <= spread < 6 and type(flip) is bool, "Bad host tiers")
    groups = defaultdict(list)
    for name in sorted(nodes):
        groups[nodes[name]].append(name)
    budget = {}
    for group in groups.values():
        for i, name in enumerate(group):
            budget[name] = 6 + (spread if i % 2 != flip else -spread)
        require(sum(budget[n] for n in group) == 6 * len(group), "Unbalanced CPU tiers")
    return budget


def inputs(path, source, run, marker, stamp, spread, flip):
    m, jobs = run.manifest, run.jobs
    frozen = read_json(source/"freeze.json")
    done = read_json(marker)
    files = done["files"]
    require(old.REQUIRED <= files.keys() == {p.name for p in path.iterdir()
            if p.is_file() and p.name != marker.name} and all(digest(path/k) == v for k,v in files.items()),
            "Missing or changed ledger")
    require(done["freeze_sha256"] == m["freeze_sha256"] == digest(source/"freeze.json")
            and done["protocol_sha256"] == m["protocol_sha256"]
            and (stamp is None or stamp == m["protocol_sha256"]), "Protocol or input drift")
    seed, arm, scene = m["seed"], m["arm"], m["scene"]
    if m["stage"] == "task4_15":
        archive = (old.ROOT/"results/host_scenarios_budget").resolve()
        require(path.parent == archive/"runs" and source == archive/"inputs"/scene
                and scene in ("w90-normal-250", "w90-normal-1000") and arm in ("Joint", "GQHA", "GQCA")
                and spread == 0 and flip is False
                and {"placement_enabled","placement_events","spread","flip","node_cpu"}.isdisjoint(m)
                and [scene, "B", seed, arm] in read_json(archive/"protocol.json")["cells"]
                and m["protocol_sha256"] == digest(archive/"protocol.json"), "Invalid archived reference")
    else:
        spacing = scene in ("flat1", "skew1")
        if spacing:
            workload = frozen["inputs"][f"m30_l3_s{seed}"]
            require(workload["load"] == workload["offered_load"] == frozen["composition"]["offered_load"] == 1
                    and .98 < workload["realized_load"] <= 1 and arm in ("Joint","JointP")
                    and spread == (3 if scene == "skew1" else 0), "Wrong placement follow-up")
        require(m["stage"] == "task4_16"
                and frozen["stage"] == ("task4_16_load" if spacing else "task4_16")
                and m["protocol_sha256"] == frozen["protocol_sha256"]
                and [scene, "B", seed, arm] in frozen["experiments"]
                and m["spread"] == spread == frozen["composition"]["spread"]
                and m["flip"] is flip is bool(spread and seed % 2)
                and m["placement_enabled"] is (arm == "JointP") and isinstance(m["placement_events"], list)
                and (arm == "JointP" or not (m["placement_events"] or m["placement_stats"])),
                "Wrong tier or placement switches")
    require(type(seed) is int and seed in frozen["seeds"] and m["group"] == "B"
            and scene == frozen["scene"]
            and path.name == f"{scene}_B_{seed}_{arm}" and m["variant"] == arm,
            "Unexpected matrix cell")
    bits = {**old.REUSED, "JointP":"GQHCA"}.get(arm, arm)
    gpu, short, host, cpu, ap = (k in bits for k in "GQHCA")
    require(arm in old.NEW | old.REUSED.keys() | {"JointP"}
            and m["switches"] == bits and m["improved_gpu"] is gpu and m["host_aware"] is host
            and m["active_cpu"] is cpu and m["ap_selected"] is ap and m["ap_forecast"] is (host and ap)
            and m["active_cache"] is False and m["move_ram"] is False
            and m["execution_policy"] == ("active" if cpu else "share")
            and m["queue_mode"] == ("short" if short else "fifo")
            and m["mq_period"] == 12 and m["mq_scenario"] == "balanced"
            and m["acceleration"]["native_failure_cache"] is (not gpu), "Wrong switches")
    beta = frozen["beta"]
    require(m["route"] == frozen["route"] == "ends" and m["read_mapping"] == ["ends", "pdt"]
            and m["ap_source"] == "estimate_ratios" and m["panel"] == m["workload"] == "datamix"
            and m["host_response"] == "min_relative_and_budgeted_input"
            and m["pool"] == frozen["pool"] and m["loader_per_gpu"] == beta == frozen["pools"][m["pool"]]
            and close(m["loader_ratio"], beta/6) and m["uncached_db_queries"]["direct"] > 0
            and m["direct_only"] is False and m["eligible_layouts"] == "native"
            and (m["policy"] == "balance") == gpu, "Changed B performance model")
    for name, key in old.BRIDGE.items():
        require((name in files) == (key in m) == gpu and (not gpu or files[name] == m[key]),
                "Wrong GPU controller artifacts")
    key = f"m30_l3_s{seed}"
    spec = frozen["inputs"][key]
    rows = jobs.values()
    templates = Counter(r["template"] for r in rows)
    require(read_json(source/"holdout/inputs"/key/"meta.json") == spec and len(jobs) == spec["jobs"] == 320
            and jobs.keys() == {f"job_{i:03d}" for i in range(1,321)}
            and all(r["reference_source"] == "requested_official_exact" for r in rows)
            and templates == spec["templates"]
            and close(m["sensitive_pct"], 100 * (len(jobs)-templates["low_sensitivity"]) / len(jobs))
            and Counter(str(r["requested_gpus"]) for r in rows) == spec["cards"]
            and Counter(r["model_key"]+"/"+r["reference_device_key"] for r in rows) == spec["requests"],
            "Changed workload or host tags")
    return tables(source, m["freeze_sha256"], beta)


def placement(m, run, nodes, budgets, stats):
    """Initial placement precedes any same-round resizing. The committed layout may differ."""
    if m["arm"] == "JointP":
        counts = Counter(m["placement_stats"])
        require(all(type(n) is int and n >= 0 for n in counts.values())
                and counts["local"] >= counts["eligible"] + counts["invalid"]
                and counts["trials"] >= counts["eligible"] >= len(m["placement_events"]),
                "Bad placement trial counts")
    seen = set()
    for event in m.get("placement_events", ()):
        job, tick, width = event["job"], event["round"], event["width"]
        src, dest, gpu = event["source"], event["dest"], event["gpu"]
        before, after = event["before"], event["after"]
        require(job not in seen and type(tick) is int and tick >= 0
                and run.origin + tick*300 == run.jobs[job]["start_time_s"]
                and src != dest and nodes[src][0] == nodes[dest][0] == gpu
                and type(width) is int and width in old.WIDTHS and width <= min(nodes[src][1], nodes[dest][1])
                and isfinite(before) and isfinite(after) and after > before+1e-10, "Bad initial placement event")
        seen.add(job)
        delta = budgets[dest] - budgets[src]
        stats["placement_changes"] += 1
        stats["placement_up" if delta > 0 else "placement_down" if delta < 0 else "placement_same"] += 1


def cpu_optimum(rates):
    """Independent 1-D DP over all tabulated quotas, including dominated points."""
    @lru_cache(maxsize=16384)
    def options(model, tag, gpu, width, equal, ram, optimize, locked):
        def score(cores):
            opts = rates.scores("ends", model, tag, gpu, ((width, cores, ram),))[-1]
            return opts[best(opts) if optimize else locked][0]

        outside = score(equal)
        grid = []
        for per_card in rates.host["cpu_per_gpu"]:
            quota = width*per_card
            speed = score(quota)
            if speed >= .8*outside - 1e-10:
                grid.append((quota, log(speed/outside)))
        return outside, tuple(grid)

    @lru_cache(maxsize=8192)
    def solve(budget, grids):
        if not all(grids):
            return 0., "no_option"
        states = {0:0.}
        for grid in grids:
            nxt = {}
            for used, value in states.items():
                for quota, gain in grid:
                    total = used + quota
                    if total <= budget + 1e-10 and (total not in nxt or value+gain > nxt[total]):
                        nxt[total] = value+gain
            states = nxt
        if not states:
            return 0., "excess"
        return max(0., max(states.values())), None

    return options, solve


def recount(path, run, topology, budgets, rates, checks):
    meta, jobs = run.manifest, run.jobs
    route = meta["route"]
    stats, previous, prior, last = Counter(), {}, {}, {}
    altered, started, active = set(), set(), set()
    totals = {key:Counter() for key in ("gpu", "template", "lookup")}
    options, solve = cpu_optimum(rates)
    with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
        for tick, line in enumerate(stream):
            row = json.loads(line)
            now, current, used, occupants = {}, {}, Counter(), defaultdict(list)
            gains, loader, cpu, moved = Counter(), Counter(), Counter(), set()
            grids = defaultdict(list)
            for e in row["running"]:
                for n, w, c, m in e["nodes"]:
                    require(old.legacy.positive(c) and old.legacy.positive(m), "Invalid CPU or memory")
                    used[n] += w
                    cpu[n] += c
                    occupants[n].append(e)
            eligible = set()
            for n, group in occupants.items():
                size = topology[n][1]
                require(used[n] <= size and cpu[n] <= size*budgets[n]+1e-8, f"{tick}/{n} over budget")
                if budgets[n] != 6:
                    stats["high_cpu_gpu_rounds" if budgets[n] > 6 else "low_cpu_gpu_rounds"] += used[n]
                if len(group) < 2 or any(len(e["nodes"]) > 1 for e in group):
                    continue
                stats["eligible"] += len(group)
                for key, counter in (("model_key","mixed_model"), ("template","mixed_template")):
                    if len({jobs[e["job"]][key] for e in group}) > 1:
                        stats[counter] += len(group)
                if meta["active_cpu"]:
                    eligible.add(n)
            stats["commit_knapsacks"] += len(eligible)
            for e in row["running"]:
                j, gpu = e["job"], e["gpu"]
                model, tag = jobs[j]["model_key"], jobs[j]["template"]
                nodes = sorted(e["nodes"])
                quota = tuple((w, c, m) for n, w, c, m in nodes)
                dk, scalar, direct, f, pipe, opts = rates.scores(route, model, tag, gpu, quota)
                require((direct or meta["group"] == "B") and direct == (e["evidence"] == "exact"),
                        "unsupported scalar source")
                top, fastest = next(iter(opts)), best(opts)
                free = bool(e["changed"] or j not in previous or previous[j][0] != dk)
                optimize = free and meta["ap_selected"]
                plan = (fastest if optimize else top) if free else previous[j][1]
                require(j not in now and plan in opts, "invalid locked plan")
                now[j] = dk, plan
                v, g, cap, share = opts[plan]
                label = f"{path.name}/{tick}/{j}"
                require(e["ap"] == (list(plan) if plan else None)
                        and e["best_ap"] == (list(top) if top else None) and e["pipe"] == pipe
                        and all(close(e[k], x) for k, x in (
                            ("scalar", scalar), ("fraction", f), ("host_cap", cap),
                            ("gpu_samples_per_s", g), ("effective_samples_per_s", v),
                            ("gpu_first_effective", opts[top][0]))), label+" AP or speed")
                width = sum(w for w, _, _ in quota)
                old.check_service(e, width, prior.get(j), label)
                current[j] = width, e["ap"]
                last[j] = v / jobs[j]["batch"]
                totals["gpu"][gpu] += width
                totals["template"][tag] += width
                totals["lookup"][e["evidence"]] += width
                stats["job_rounds"] += 1
                stats["opaque_rounds"] += int(top is None)
                stats["multi_rounds"] += int(len(opts) > 1)
                stats["multi_decisions"] += int(free and len(opts) > 1)
                stats["locked_rounds"] += int(not free and len(opts) > 1)
                stats["decision_opportunities"] += int(free and fastest != top)
                stats["fallback_gpu_rounds"] += int(not direct)*width
                stats["input_binding_actual"] += int(v < g*f-1e-9)
                stats["opaque_binding"] += int(top is None and v < g*f-1e-9)
                if plan != top:
                    stats["nondefault_rounds"] += 1
                    if free:
                        stats["nondefault_decisions"] += 1
                        stats["alt_first_start"] += int(j not in started)
                        stats["alt_wrn"] += int(model == "wide_resnet_500M_256")
                        category = {(1, 2, 1): "to_dp2", (1, 1, 2): "to_mp2"}.get(plan, "to_mixed")
                        stats[category] += 1
                    altered.add(j)
                started.add(j)
                for i, (n, w, c, m) in enumerate(nodes):
                    size = topology[n][1]
                    weight = w*size/used[n]
                    equal = budgets[n]*weight
                    require(close(m, 62.5*weight), label+" cache share")
                    loader[n] += share[i]
                    require(0 <= share[i] <= c*rates.ratio+1e-9
                            and loader[n] <= budgets[n]*size*rates.ratio+1e-8, label+" loader CPU overspend")
                    if not close(c, equal):
                        require(n in eligible and c/w in rates.host["cpu_per_gpu"], label+" CPU grid")
                        moved.add(n)
                        active.add(j)
                        stats["active_contracts"] += 1
                    if n not in eligible:
                        continue
                    outside, grid = options(model, tag, gpu, w, equal, m, optimize, plan)
                    require(v >= .8*outside - 1e-8, label+" service floor")
                    gains[n] += log(v/outside)
                    grids[n].append(grid)
            for n in eligible:
                objective, empty = solve(topology[n][1]*budgets[n], tuple(grids[n]))
                require(abs(gains[n]-objective) <= 1e-8, f"{tick}/{n} CPU objective")
                if n in moved:
                    require(not empty and gains[n] > 0 and all(e["nodes"][0][2]/e["nodes"][0][1]
                            in rates.host["cpu_per_gpu"] for e in occupants[n]), "Invalid quota change")
                    stats["dp_gain_nodes"] += 1
                if empty:
                    stats["grid_empty_commits"] += 1
                    stats["grid_no_option_commits"] += int(empty == "no_option")
            previous, prior = now, current
    stats["nondefault_jobs"] = len(altered)
    stats["active_jobs"] = len(active)
    require(started == jobs.keys() and stats["nondefault_decisions"] ==
            sum(stats[k] for k in ("to_dp2", "to_mp2", "to_mixed")), "Decision accounting")
    require(tick+1 == checks["slot_decisions"]+checks["slot_quiet_rounds"] == run.metrics["rounds"]
            and sum(totals["gpu"].values()) == checks["slot_gpu_rounds"]
            and totals["lookup"].keys() <= {"exact","native_fallback"}, "Duration or GPU coverage")
    for key, counts in totals.items():
        require(counts == run.metrics["gpu_rounds_by_"+key], "Wrong card-round totals by "+key)
    for j, speed in last.items():
        require(close(speed, jobs[j]["rate_iterations_per_s"]), j+" final service")
    return stats


def summary(path, run, stats, checks):
    m = run.manifest
    report = m["ap_stats"]
    forecasts = report.get("forecast_knapsacks", 0)
    commits, missed = stats["grid_empty_commits"], stats["grid_no_option_commits"]
    calls, absent = report.get("grid_empty_calls", 0), report.get("grid_no_option_calls", 0)
    require(stats["active_contracts"] == report.get("active_node_contracts", 0)
            and stats["commit_knapsacks"] == report.get("commit_knapsacks", 0)
            and commits == report.get("grid_empty_commits", 0)
            and missed == report.get("grid_no_option_commits", 0)
            and all(type(x) is int and x >= 0 for x in (forecasts, calls, absent))
            and (m["host_aware"] and m["active_cpu"] or not forecasts)
            and 0 <= absent-missed <= calls-commits <= forecasts
            and ((calls > absent) == (report.get("grid_min_excess_max", 0) > 0)), "CPU solver accounting")
    prices, previews = (report.get(k, 0) for k in ("gpu_only_prices", "gpu_only_previews"))
    if m["improved_gpu"] and not m["host_aware"]:
        require(prices > 0 and previews > 0 and not forecasts, "GPU-only scoring not exercised")
    else:
        require(prices == previews == 0, "GPU-only scoring outside ablation")
    stats.update(forecast_knapsacks=forecasts, grid_empty_calls=calls, grid_no_option_calls=absent)
    swaps = read_json(path/"swap_events.json")
    require(len(swaps) == m["swap_exceptions"] and all(x["unchanged"] and x["line"] == 835 for x in swaps),
            "Unverified native exception")
    stats["native_guard_skips"] = len(swaps)
    stats["rounds"] = run.metrics["rounds"]
    for k in ("slot_gpu_rounds","slot_reconfigs","slot_reconfig_s","mq_tried","mq_failed"):
        require(int(checks[k]) == checks[k], k)
        stats[k] = int(checks[k])
    block = {j:old.clocks(r) for j,r in run.jobs.items()}
    score = old.metrics(block)
    require(stats["job_rounds"] == checks["slot_job_rounds"]
            and stats["job_rounds"]*300 == sum(t-w for t,w,_ in block.values())
            and all(run.metrics[k+"_s"] == score[k] for k in ("mean_jct","p95_jct","mean_queue")),
            "Completion, wait or JCT drift")


def audit(path, source, spread=0, flip=False, *, stamp=None, replay_lp=False):
    """Check one completed B run against its scene's freeze.json and holdout directory."""
    path, source = Path(path).resolve(), Path(source).resolve()
    marker = path/"complete.json"
    original = digest(marker)
    run = old.legacy.load_run(path)
    m = run.manifest
    rates = inputs(path, source, run, marker, stamp, spread, flip)
    with old.LOCK, patch.object(old.legacy, "BACKGROUND", source):
        nodes, checks = old.legacy.arrivals_and_slots(path, run)
    budgets = node_budget(nodes, spread, flip)
    if m["stage"] == "task4_16":
        require(m["node_cpu"] == budgets, "Host CPU mismatch")
    stats = recount(path, run, nodes, budgets, rates, checks)
    placement(m, run, nodes, budgets, stats)
    summary(path, run, stats, checks)
    if m["improved_gpu"]:
        feasible = old.available(rates.rates, False)
        old.targets(path, m, run.jobs, nodes, rates, feasible, checks, stats)
        if replay_lp:
            old.replay_lp(path, m, run.jobs, nodes, rates, feasible)
    require(digest(marker) == original, "Changed completion marker during audit")
    return {k: stats[k] for k in FIELDS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--spread", type=int, default=0)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--stamp")
    parser.add_argument("--replay-lp", action="store_true")
    args = parser.parse_args()
    for path in args.paths:
        counts = audit(path, args.source, args.spread, args.flip, stamp=args.stamp, replay_lp=args.replay_lp)
        print(json.dumps(dict(run=path.name, **counts), allow_nan=False))
