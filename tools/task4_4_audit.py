"""Recompute Task 4.4 paired job, slot, allocation, order and intervention ledgers."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_7_audit import check_jobs, primary
from task4_3_analysis import timing
from task4_3_audit import expected, check_orders
import task4_2_audit as prior
import task4_4_host as host
import task4_4_gpu as gpu
import task4_4_matrix as m


REUSED = m.REUSED
MODULES = ("task4_4_audit", "task4_4_matrix", "task4_4_host", "task4_4_gpu",
           "task4_3_analysis", "task4_3_audit", "task4_2_audit", "task4_2_priority_check",
           "task3_9_audit", "task3_9_slots", "task3_8_audit", "task3_7_audit", "task3_5_audit",
           "task3_4_audit", "task3_3_audit", "task3_2_audit", "task3_2_allocate",
           "task3_1_analysis", "task3_1_audit", "task2_9_simulate")


def arrivals(jobs, rates, catalog, enabled, recorded=None):
    """The numeric aliases follow CSV order. Every submission in a round has equal native priority."""
    groups = defaultdict(list)
    scores = {}
    for name, job in sorted(jobs.items()):
        groups[job["arrive_round"]].append(name)
        scores[name] = expected(job, job["input_iter"]*job["batch"], rates, catalog, {}, 0)
    wanted = []
    for tick, before in sorted(groups.items()):
        after = sorted(before, key=scores.get) if enabled else before
        wanted.append(dict(round=tick, before=before, after=after))
    if recorded is not None:
        require(recorded == wanted, "Invalid first attempt order, cohort, tie break or submission clock")
    return len(wanted), sum(event["before"] != event["after"] for event in wanted)


def device_changes(decisions, nodes, jobs):
    """Distinguish an initial type choice from a later change, even following a pause."""
    last = {}
    initial = running = resumed = 0
    for decision in decisions:
        prior_active = {name for row in decision["before"].values() for name in row if name}
        after = {name:nodes[node][0] for node, row in decision["after"].items() for name in row if name}
        for name, kind in after.items():
            if name not in last:
                initial += kind != jobs[name]["reference_device_key"].split("_")[1]
            elif kind != last[name]:
                running += name in prior_active
                resumed += name not in prior_active
        last.update(after)
    require(last.keys() == jobs.keys(), "Missing first GPU assignment")
    return dict(first_type_changes=initial, running_type_changes=running, resume_type_changes=resumed)


def switches(arm, stats):
    """Check actual contracts and recorded actions, independently of the names in run.json."""
    if arm in ("no_cpu", "no_host"):
        require(stats["cpu_changed_job_rounds"] == 0, "Disabled CPU quota was reassigned")
    if arm in ("no_cache", "no_host"):
        require(stats["ram_changed_job_rounds"] == 0, "Disabled cache quota was reassigned")
    for mode in gpu.MODES:
        require(prior.count(stats, "ablate_"+mode) == int(mode == arm), "GPU ablation marker mismatch")
    if arm == "no_cross":
        require(not stats["pair_htc"] and not stats["pair_swap"], "Cross-type transfer survived ablation")
        require(not stats["running_type_changes"], "Running GPU type change survived ablation")
    if arm == "no_transfer":
        require(not stats["pair_trials"] and not stats["pair_commits"], "Paired action survived ablation")
    if arm == "no_preview":
        # Both layouts are evaluated for each valid pair. Some valid pairs lose to a regular upgrade.
        tested = stats["pair_commits"] + prior.count(stats, "pair_preview_rejected") + \
                 prior.count(stats, "pair_time_rejected")
        layouts = prior.count(stats, "nominal_layouts")
        require(not prior.count(stats, "preview_node_plans") and
                prior.count(stats, "nominal_previews") == prior.count(stats, "preview_candidates") and
                layouts % 2 == 0 and tested <= layouts//2 <= stats["pair_trials"],
                "Node preview survived ablation")
    else:
        require(not prior.count(stats, "nominal_previews") and not prior.count(stats, "nominal_layouts"),
                "Unexpected nominal preview")


def fingerprints(path):
    names = (*prior.FILES, "slots.jsonl.gz", "schedule.json", "swap_events.json", "policy.json")
    optional = ("bridge.json", "targets.jsonl.gz", "complete.json", "arrivals.json", "orders.json")
    return {k:digest(path/k) for k in (*names, *(x for x in optional if (path/x).exists()))}


def recorded_switches(info, arm, files):
    resource, arrival, restart = m.flags(arm)
    require(info["slots_sha256"] == files["slots.jsonl.gz"], "Slot digest mismatch after stream close")
    require(info["switches"] == dict(resource=resource, arrival=arrival, restart=restart,
            active_cpu=resource and arm not in ("no_host", "no_cpu"),
            active_cache=resource and arm not in ("no_host", "no_cache")), "Incorrect switches")


def actions(path, run, arm, stats, nodes, rates, catalog, files):
    resource, arrival, restart = m.flags(arm)
    info = run.manifest
    with gzip.open(path/"slots.jsonl.gz", "rb") as stream:
        decisions = list(map(loads, stream))
    stats.update(device_changes(decisions, nodes, run.jobs))
    if resource:
        log = read_json(path/"bridge.json")
        require(log["parent"] == "balance" and log["arm"] == "priority" and
                not log.get("releases") and "orders.json" not in files, "Unexpected bridge")
        stats.update(prior.exchange_totals("balance", log["moves"], stats, decisions, nodes, run.jobs))
    else:
        require("bridge.json" not in files and "targets.jsonl.gz" not in files and
                read_json(path/"policy.json") == {}, "Additional policy on Share")
        log = {"orders": []}
        if arm != "share":
            require(info["orders_sha256"] == files["orders.json"], "Changed restart ledger")
            log = read_json(path/"orders.json")
            require(log["stats"].keys() <= {"priority_batches", "priority_changed",
                                            "arrival_batches", "reordered_batches"}, "Unexpected Share actions")
            stats.update(log["stats"])
        prior.check_moves(path, run, stats, nodes)

    if restart:
        check_orders(path, run, stats, nodes, decisions, log, "priority")
    else:
        require(not log.get("orders") and not stats.get("priority_batches") and
                not stats.get("priority_changed"), "Unexpected restart reorder")
    for key in ("priority_batches", "priority_changed"):
        stats.setdefault(key, 0)

    # Task 4.3 did not log new-arrival identities. Its Priority stored both counts.
    records = None
    if arm not in REUSED:
        require(info["arrivals_sha256"] == files["arrivals.json"], "Changed arrival ledger")
        records = read_json(path/"arrivals.json")
        require(isinstance(records, list), "Invalid arrival ledger")
    batches, changed = arrivals(run.jobs, rates, catalog, arrival, records)
    if resource:
        require((stats.get("arrival_batches"), stats.get("reordered_batches", 0)) == (batches, changed),
                "Wrong number of first attempt changes")
    if not arrival:
        require(not stats.get("reordered_batches"), "Unexpected initial reordering")
    stats.update(arrival_batches=batches, reordered_batches=changed, arrival_ledger=int(records is not None))
    prior.policy_checks("balance" if resource else "share", stats)
    require(prior.count(stats, "first_proposals") <= len(run.jobs), "Repeated opening proposal")
    switches(arm, stats)


def inspect(cell, base, plan):
    """Read archived and new artifacts through the same checks. Never trust predicted execution."""
    arm = cell.policy
    resource, arrival, restart = m.flags(arm)
    path, src = m.folder(base, cell), m.source(base, cell)
    files = fingerprints(path)
    run = load_run(path)
    info = run.manifest
    ref = load_run(m.folder(base, cell._replace(policy="share")))
    check_pair(run, ref)
    require(info.get("variant", info["policy"]) == arm and
            info["policy"] == ("priority" if resource else "share") and
            info["execution_policy"] == ("active" if resource else "share"), "Wrong intervention")
    require(info["freeze_sha256"] == digest(path.parent.parent/"freeze.json"), "Wrong freeze")
    if arm in (*host.MODES, *gpu.MODES):
        require(info["ablation_sha256"] == digest(base/"addendum.json"), "Changed ablation plan")
    if arm not in REUSED:
        recorded_switches(info, arm, files)
    else:
        require(all(digest(path/k) == v for k,v in plan["controls"][path.name].items()),
                "Archived control changed")
    if arm != "share":
        require(read_json(path/"complete.json") == dict(run_sha256=files["run.json"],
                freeze_sha256=info["freeze_sha256"]), "Incomplete replay")
    require((info["mix"], info["load"], info["seed"], info["cpu"], info["ram"], info["supply"]) ==
            (30, 3, cell.seed, 6, 62.5, 1.1) and info["fast"] and not info["capped"] and
            not run.metrics["gpu_runtime_modules"] and len(run.jobs) == 320 and
            info["labels_sha256"] == ref.manifest["labels_sha256"], "Unexpected workload or runtime")
    for name, key in ((m.hold.TRACE, "trace"), (m.hold.SPEC, "topology"), ("labels.json", "labels")):
        require(digest(src/name) == info[key+"_sha256"], "Changed "+name)
    nodes = topology(src/m.hold.SPEC)
    require(len(nodes) == 42 and sum(n for _, n in nodes.values()) == 128, "Changed cluster")
    catalog, rates = read_json(prior.CATALOG), read_json(prior.ORACLE/"gpu_rates.json")
    check_jobs(run, primary.source_rows(src/m.hold.TRACE), nodes, read_json(src/"labels.json"), rates)

    # Native verifies physical slots, migration budgets, per-job progress, completion, charges,
    # before/after GPU ownership and observed speed. Re-solve each contract on actual node members.
    with host.install(arm) if arm in host.MODES else nullcontext():
        stats = prior.native(path, run, nodes, rates, catalog)
    actions(path, run, arm, stats, nodes, rates, catalog, files)
    evidence = run.metrics["gpu_rounds_by_lookup"]
    row = dict(run=path.name, **cell._asdict(), resources=int(resource), arrival=int(arrival),
               restart=int(restart), jobs=len(run.jobs), rounds=run.metrics["rounds"],
               scheduler_s=run.metrics["schedule_total_wall_s"], exact_gpu_rounds=evidence.get("exact", 0),
               fallback_gpu_rounds=evidence.get("native_fallback", 0), **stats)
    timing(path, run, row, files)
    require(files == fingerprints(path), "Output changed during audit")
    return row, files


def checksum(payload):
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf8")).hexdigest()


def checked(cell, base, plan, context, resume):
    path = m.folder(base, cell)
    cache = base/"ledger_cache"/(path.name+".json")
    if resume and cache.is_file():
        item = read_json(cache)
        stored = item.pop("checksum", None)
        if stored == checksum(item) and item["context"] == context and \
                item["files"] == fingerprints(path) and item["row"]["run"] == path.name and \
                item["row"]["policy"] == cell.policy and item["row"]["seed"] == cell.seed:
            return item["row"], item["files"]
    row, files = inspect(cell, base, plan)
    item = dict(context=context, row=row, files=files)
    write_json(cache, dict(checksum=checksum(item), **item))
    return row, files


def audit(base, arena, workers=4, resume=False, partial_only=False):
    plan = m.verify(base, arena)
    cells = tuple(m.cells(plan))
    require(len(cells) == len(set(cells)) == 112 and len({c.policy for c in cells}) == 14 and
            {c.seed for c in cells} == set(range(4601, 4609)), "Missing or duplicate design cells")
    expected_dirs = {m.folder(base, c) for c in cells if c.policy not in REUSED}
    if partial_only:
        cells = [c for c in cells if c.policy in REUSED or (m.folder(base,c)/"complete.json").is_file()]
    else:
        require(set((base/"runs").iterdir()) == expected_dirs, "Missing or extra run folders")
    context = dict(freeze_sha256=digest(base/"freeze.json"), addendum_sha256=digest(base/"addendum.json"),
                   auditors={k:prior.code(k) for k in MODULES}, catalog_sha256=digest(prior.CATALOG),
                   rates_sha256=digest(prior.ORACLE/"gpu_rates.json"))
    require(context["rates_sha256"] == read_json(prior.ORACLE/"run.json")["gpu_rates_sha256"] and
            context["catalog_sha256"] == read_json(m.folder(base,cells[0]._replace(policy="share"))/
                                                   "run.json")["catalog_sha256"], "Changed rate table")
    one = partial(checked, base=base, plan=plan, context=context, resume=resume)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(one, cells))
    rows = [r for r, _ in pairs]
    files = {r["run"]:f for r, f in pairs}
    require(len(rows) == len(files) == len(cells) and m.verify(base, arena) == plan, "Audit coverage drift")
    result = dict(complete_matrix=not partial_only, **context, runs=len(rows), files=files,
                  jobs=sum(r["jobs"] for r in rows), rounds=sum(r["rounds"] for r in rows),
                  budget_violations=0, rate_mismatches=0)
    if not partial_only:
        fields = dict.fromkeys(k for row in rows for k in row)
        write_csv(base/"audit.csv", [fields | r for r in rows])
        result["csv_sha256"] = digest(base/"audit.csv")
        write_json(base/"audit.json", result)
    print("Partial ledger cache" if partial_only else "Full audit", len(rows), "runs",
          result["jobs"], "jobs", result["rounds"], "rounds")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=m.BASE)
    parser.add_argument("--arena", type=Path, default=m.ARENA)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse matching per-run audit entries.")
    parser.add_argument("--partial", action="store_true", help="Cache completed runs without publishing an audit.")
    args = parser.parse_args()
    audit(args.base.resolve(), args.arena.resolve(), args.workers, args.resume, args.partial)
