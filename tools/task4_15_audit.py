"""Read-only audit of a Task 4.15 ablation cell against the original 4.13 holdout."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_8_plan import WIDTHS, device
from task3_9_slots import occupancy, unique
from task4_4_verify import INPUTS
from task4_5_verify import clocks, metrics
from task4_6_audit import available
from task4_7_matrix import code
import task4_9_audit as legacy
from task4_10_audit import LOCK, check_service
from task4_13_verify import COUNTS, best, close, recount, tables


SCENE = "w90-quad-125"
PARENT = ROOT/"results/task4_13/confirm"
SOURCE = PARENT/SCENE
NEW = {"Q", "G", "GQ", "GQH", "GQC", "GQA", "GQHA", "GQCA", "GHCA", "QCA"}
REUSED = {"S0": "", "Fixed": "GQHC", "Joint": "GQHCA"}
FIELDS = (*COUNTS, "commit_knapsacks", "forecast_knapsacks", "lp_solves",
          "lp_configurations", "lp_targets", "lp_hits", "mq_tried", "mq_failed")
REQUIRED = {"run.json", "jobs.json", "metrics.json", "rounds.jsonl.gz",
            "slots.jsonl.gz", "queues.json", "swap_events.json"}
BRIDGE = {"bridge.json": "bridge_sha256", "targets.jsonl.gz": "targets_sha256"}


def manifest(path):
    base = path.parents[1]
    regression = base.name == "regression"
    protocol = (base.parent if regression else base)/"protocol.json"
    plan = read_json(protocol)
    m = read_json(path/"run.json")
    done = read_json(path/"complete.json")
    files = done["files"]
    require(REQUIRED <= files.keys() == {p.name for p in path.iterdir()
            if p.is_file() and p.name != "complete.json"} and
            all(digest(path/k) == v for k, v in files.items()), "Missing or changed ledger")
    parent = read_json(PARENT/"audit.json")
    frozen = read_json(SOURCE/"freeze.json")
    require(m["protocol_sha256"] == done["protocol_sha256"] == digest(protocol)
            and set(plan["code"]) == {"task4_15_run", "task4_15_policy", "task4_15_fast"}
            and code(plan["code"]) == plan["code"] and code(frozen["modules"]) == frozen["modules"]
            and plan["audit_sha256"] == digest(PARENT/"audit.json") and parent["verified"]
            and plan["parent_sha256"] == m["freeze_sha256"] == done["freeze_sha256"]
            == parent["freeze"][SCENE] == digest(SOURCE/"freeze.json")
            and digest(PARENT/"runs.csv") == parent["uncompressed_sha256"]["runs.csv"],
            "Changed experiment, implementation or 4.13 anchor")
    group, seed, arm = m["group"], m["seed"], m["arm"]
    require(path.name == f"{SCENE}_{group}_{seed}_{arm}" and path.parent.name == "runs"
            and m["stage"] == plan["stage"] == "task4_15" and frozen["stage"] == "task4_13"
            and m["scene"] == plan["scene"] == frozen["scene"] == SCENE
            and group in ("B", "D") and group in plan["groups"] and type(seed) is int
            and seed in frozen["seeds"] == plan["seeds"] == list(range(53101, 53109))
            and (arm in {"S0", "Joint"} and seed == 53101 if regression else arm in NEW)
            and arm == m["variant"] and set(plan["new"]) == NEW
            and plan["arms"] == {**REUSED, **{k:k for k in NEW}}, "Unexpected matrix cell")
    bits = REUSED.get(arm, arm)
    gpu, short, host, cpu, ap = (k in bits for k in "GQHCA")
    require(m["switches"] == bits and m["improved_gpu"] is gpu and m["host_aware"] is host
            and m["active_cpu"] is cpu and m["ap_selected"] is ap
            and m["ap_forecast"] is (host and ap) and m["active_cache"] is False
            and m["move_ram"] is False and m["direct_only"] is (group == "D")
            and m["eligible_layouts"] == ("direct" if group == "D" else "native")
            and m["execution_policy"] == ("active" if cpu else "share")
            and m["queue_mode"] == ("short" if short else "fifo")
            and m["mq_period"] == 12 and m["mq_scenario"] == "balanced"
            and m["acceleration"]["native_failure_cache"] is (not gpu), "Wrong ablation switches")
    require(m["route"] == frozen["route"] == "ends" and m["read_mapping"] == ["ends", "pdt"]
            and m["ap_source"] == "estimate_ratios" and m["panel"] == m["workload"] == "datamix"
            and m["host_response"] == "min_relative_and_budgeted_input"
            and m["pool"] == frozen["pool"] == "eighth" and m["sensitive_pct"] == 75.
            and m["loader_per_gpu"] == frozen["beta"] == frozen["pools"]["eighth"] == .125
            and close(m["loader_ratio"], .125/6), "Changed host execution model")
    history = m["uncached_db_queries"]
    require(history["direct"] > 0 and (group == "B" or not history.get("fallback")),
            "Unexpected GPU lookup")
    for name, key in BRIDGE.items():
        require((name in files) == (key in m) == gpu and (not gpu or files[name] == m[key]),
                "Wrong GPU controller artifacts")
    require((m["policy"] == "balance") == gpu, "Wrong controller")
    return m, frozen


def job_inputs(path, m, frozen):
    rows = sorted(read_json(path/"jobs.json"), key=lambda j:j["job"])
    jobs = {j["job"]:j for j in rows}
    seed = m["seed"]
    spec = frozen["inputs"][f"m30_l3_s{seed}"]
    src = SOURCE/"holdout/inputs"/f"m30_l3_s{seed}"
    require(read_json(src/"meta.json") == spec and len(rows) == spec["jobs"] == 320
            and jobs.keys() == {f"job_{i:03d}" for i in range(1,321)}
            and all(j["reference_source"] == "requested_official_exact" for j in rows)
            and Counter(j["template"] for j in rows) == spec["templates"]
            and Counter(str(j["requested_gpus"]) for j in rows) == spec["cards"]
            and Counter(j["model_key"]+"/"+j["reference_device_key"] for j in rows) == spec["requests"],
            "Changed workload")
    signature = sha256(json.dumps([[j[k] for k in INPUTS] for j in rows]).encode()).hexdigest()
    with (PARENT/"runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        matched = [r for r in csv.DictReader(stream) if r["scene"] == SCENE
                   and r["group"] == m["group"] and int(r["seed"]) == seed]
    require(len(matched) == 3 and {r["arm"] for r in matched} == REUSED.keys()
            and all(r["inputs"] == signature for r in matched), "Unpaired job inputs")
    return jobs, topology(src/"sim_cluster_spec.json")


def nominal(m, rates, model, tag, gpu, n, capacity):
    """Recover a compact offer prior to any packing, using the declared H and A switches."""
    if not m["host_aware"]:
        return rates.rates[model][device(gpu,n,capacity)][0]
    width = min(n,capacity)
    quotas = ((width,6*width,62.5*width),)*(n//width)
    scores = rates.scores("ends",model,tag,gpu,quotas)[-1]
    plan = best(scores) if m["ap_selected"] else next(iter(scores))
    return scores[plan][0]


def targets(path, m, jobs, nodes, rates, feasible, checks, stats):
    """Count all feasible LP columns and match target pairs to physical slots."""
    bridge = read_json(path/"bridge.json")
    info, lp = bridge["events"], bridge["lp"]
    capacity = dict(nodes.values())
    cards = Counter()
    for g, n in nodes.values():
        cards[g] += n
    choices = {model:{(g,n) for g,cap in capacity.items() for n in WIDTHS
                      if n <= cards[g] and device(g,n,cap) in row}
               for model,row in feasible.items()}
    # The bridge memoizes offers by model and template. Reconstruct how many of
    # the old relative prices must have changed, including the raw GPU arm.
    pairs = {(r["model_key"],r["template"]) for r in jobs.values()}
    i, j = rates.host["cpu_per_gpu"].index(6), rates.host["ram_gb_per_gpu"].index(62.5)
    rerated = 0
    for model, tag in pairs:
        f = rates.host["templates"][tag]["fractions"][i][j]
        for gpu, n in choices[model]:
            raw = feasible[model][device(gpu,n,capacity[gpu])][0]
            price = nominal(m, rates, model, tag, gpu, n, capacity[gpu])
            rerated += abs(price-raw*f) > 1e-9
    require(info["rerated_offers"] == rerated, "Invalid GPU price changes")
    if not m["host_aware"]:
        require(m["ap_stats"]["gpu_only_prices"] >= sum(len(choices[model]) for model,_ in pairs)
                and m["ap_stats"]["gpu_only_previews"] >= info.get("preview_candidates",0),
                "GPU-only price or preview coverage")
    options = {j:choices[r["model_key"]] for j,r in jobs.items()}
    with gzip.open(path/"targets.jsonl.gz", "rb") as lines, gzip.open(path/"slots.jsonl.gz", "rb") as slots:
        events = (json.loads(line, object_pairs_hook=unique) for line in lines)
        for record in map(json.loads, slots):
            tick = record["round"]
            active = {j for j,r in jobs.items() if r["arrive_round"] <= tick
                      and (tick+1)*300 < r["completion_time_s"]}
            if not active:
                continue
            event = next(events, None)
            require(event and event["round"] == tick and event["targets"]
                    and event["targets"].keys() <= active, "Missing or mistimed LP targets")
            layout = occupancy(record["after"], nodes, f"Round {tick}")
            usage, hits = Counter(), 0
            for j,(gpu,n) in event["targets"].items():
                require(type(n) is int and (gpu,n) in options[j], "Ineligible LP target")
                usage[gpu] += n
                hits += j in layout and sum(layout[j].values()) == n and all(
                    nodes[node][0] == gpu for node in layout[j])
            require(usage <= cards and event["hits"] == hits, "LP capacity or hit mismatch")
            stats["lp_solves"] += 1
            stats["lp_configurations"] += sum(len(options[j]) for j in active)
            stats["lp_targets"] += len(event["targets"])
            stats["lp_hits"] += hits
        require(next(events, None) is None, "Extra LP targets")
    require(bridge["arm"] == "balance" and info["events"] == checks["slot_decisions"]
            and info["targets"] == stats["lp_targets"] and info["hits"] == stats["lp_hits"]
            and lp["solves"] == stats["lp_solves"] and lp["configurations"] == stats["lp_configurations"],
            "Wrong LP diagnostics")


def contracts(path, m, jobs, rates, checks):
    cpu, ap, host = m["active_cpu"], m["ap_selected"], m["host_aware"]
    # The old verifier couples AP selection with DP eligibility. When only AP is enabled,
    # verify every CPU share against equal division and discard hypothetical solver counts.
    role = "Joint" if ap else ("Fixed" if cpu else "S0")
    stats = recount(path, dict(m, arm=role), jobs, rates)
    if not cpu:
        require(stats["active_contracts"] == 0, "CPU movement with passive quotas")
        stats["commit_knapsacks"] = stats["grid_empty_commits"] = 0
    require((ap or not stats["nondefault_rounds"])
            and (m["group"] == "B" or not stats["fallback_gpu_rounds"]), "Invalid AP or D execution")
    reported = m["ap_stats"]
    forecasts = reported.get("forecast_knapsacks", 0)
    calls = reported.get("grid_empty_calls", 0)
    require(stats["active_contracts"] == reported.get("active_node_contracts", 0)
            and stats["commit_knapsacks"] == reported.get("commit_knapsacks", 0)
            and stats["grid_empty_commits"] == reported.get("grid_empty_commits", 0)
            and type(forecasts) is int and forecasts >= 0 and (host and cpu or not forecasts)
            and type(calls) is int and 0 <= calls-stats["grid_empty_commits"] <= forecasts
            and (not calls or reported["grid_min_excess_max"] > 0), "Invalid CPU solver accounting")
    prices, previews = (reported.get(k, 0) for k in ("gpu_only_prices", "gpu_only_previews"))
    if m["improved_gpu"] and not host:
        require(prices > 0 and previews > 0 and not forecasts, "GPU-only scoring not exercised")
    else:
        require(prices == previews == 0, "GPU-only scoring outside ablation")
    stats.update(forecast_knapsacks=forecasts, grid_empty_calls=calls)
    swaps = read_json(path/"swap_events.json")
    require(len(swaps) == m["swap_exceptions"] and all(x["unchanged"] and x["line"] == 835 for x in swaps),
            "Unverified native exception")
    stats["native_guard_skips"] = len(swaps)
    for k in ("slot_gpu_rounds","slot_reconfigs","slot_reconfig_s","rounds","mq_tried","mq_failed"):
        require(int(checks[k]) == checks[k], k)
        stats[k] = int(checks[k])
    block = {j:clocks(r) for j,r in jobs.items()}
    score, summary = metrics(block), read_json(path/"metrics.json")
    require(stats["job_rounds"] == checks["slot_job_rounds"]
            and stats["job_rounds"]*300 == sum(t-w for t,w,_ in block.values())
            and summary["completed"] == summary["submitted"] == 320
            and all(summary[k+"_s"] == score[k] for k in ("mean_jct","p95_jct","mean_queue")),
            "Completion, wait or JCT drift")
    return stats


def replay_lp(path, m, jobs, nodes, rates, feasible):
    """Optional re-solve of every logged LP using independent rank and host scoring."""
    import task4_7_audit as lp

    class Offers(lp.TargetReplay):
        def choices(self, job):
            mk, tag = job["model_key"], job["template"]
            if (mk,tag) not in self.demand:
                options, top = super().choices(job)
                adjusted = [o._replace(speed=nominal(m, rates, mk, tag, o.gpu, o.cards,
                                                      self.capacity[o.gpu])) for o in options]
                self.demand[mk,tag] = adjusted, top
            return self.demand[mk,tag]

    with LOCK, patch.object(lp, "TargetReplay", Offers):
        lp.replay_targets(path, jobs, nodes, feasible, rates.host, False)


def _audit(path, resolve_lp):
    path = Path(path).resolve()
    original = digest(path/"complete.json")
    m, frozen = manifest(path)
    jobs, nodes = job_inputs(path, m, frozen)
    with LOCK, patch.object(legacy, "BACKGROUND", SOURCE), patch.object(legacy, "check_service", check_service):
        checks = legacy.verify(path)
    rates = tables(SOURCE, m["freeze_sha256"], frozen["beta"])
    stats = contracts(path, m, jobs, rates, checks)
    if m["improved_gpu"]:
        feasible = available(rates.rates, m["direct_only"])
        targets(path, m, jobs, nodes, rates, feasible, checks, stats)
        if resolve_lp:
            replay_lp(path, m, jobs, nodes, rates, feasible)
    require(digest(path/"complete.json") == original, "Changed completion marker during audit")
    return {k:stats[k] for k in FIELDS}


def audit(path):
    """Verify one completed run and return a flat dictionary of replay counters."""
    return _audit(path, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--replay-lp", action="store_true", help="Also re-solve LP targets from the audited rounds")
    args = parser.parse_args()
    for folder in args.paths:
        print(json.dumps(dict(run=folder.name, **_audit(folder, args.replay_lp)), allow_nan=False))
