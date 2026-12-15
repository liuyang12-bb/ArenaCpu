"""Independently check Task 4.5 queue, start order, native slots and host contracts."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_analysis import INPUTS, SCENARIO, SOURCES, load_run, signature
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_7_audit import check_jobs, primary
import task3_9_slots as slots
from task3_9_slots import FIT, INTRO, LIMITS, RESTART, SWAP, UPGRADE
import task4_2_audit as prior
from task4_3_analysis import timing
from task4_3_audit import expected
import task4_4_audit as legacy
import task4_5_matrix as m


SCENARIOS = {"balanced":12, "ordinary":12, "high":12, "fast":6, "slow":24}
ORDERS = ("fifo", "backfill", "short")
MODULES = ("task4_5_audit", "task4_5_matrix", *legacy.MODULES)
COUNTERS = ("mq_new_starts", "mq_pending_starts", "mq_tried", "mq_failed", "mq_backfill_starts",
            "mq_promoted_starts", "mq_promotions", "mq_level_1_starts", "mq_level_2_starts",
            "mq_level_3_starts", "mq_stop_empty", "mq_stop_blocked", "mq_stop_capacity",
            "mq_stop_limit", "mq_violations", "slot_restart_commits", "slot_same_round_restarts",
            "slot_fit_commits", "peak_restart_trials")


def reconstruct(ready, levels, seconds, mode, started, waiting, retained, capacity=128):
    """Infer each attempt outcome from physical starts, never from the queue log.

    Each level begins in original enqueue order. Once a job is infeasible, only
    untried members of that same level may start at this scheduling event.
    """
    require(mode in ORDERS and 0 <= retained <= capacity, "Invalid launch mode or occupancy")
    candidates = deque(sorted(ready, key=levels.get))
    if mode == "short":
        candidates = deque(sorted(ready, key=lambda j:(levels[j], seconds[j])))
    fail = None
    attempts = []
    accepted = set()
    backfills = restarts = 0
    while True:
        if not candidates:
            stop = "empty"
            break
        if fail is not None and levels[candidates[0]] != fail:
            stop = "blocked"
            break
        if retained + len(accepted) >= capacity:
            stop = "capacity"
            break
        if restarts >= LIMITS["restarts"]:
            stop = "limit"
            break
        job = candidates.popleft()
        succeed = job in started
        attempts.append([job, succeed])
        if succeed:
            accepted.add(job)
            restarts += job in waiting
            backfills += fail is not None
        elif fail is None:
            fail = levels[job]
            if mode == "backfill":
                # Only the remainder of the blocked tier can be backfilled.
                candidates = deque(sorted(candidates, key=lambda j:(levels[j], seconds[j])))
    require(accepted == started, "Unauthorized launch after blockage, capacity or restart limit")
    return attempts, stop, backfills


def phases(decision, arrivals, ended, waiting, running, fragmented, stats, attempts, launches, text):
    """The admission budget is drawn once, by FIT if new jobs exist and otherwise RESTART."""
    names = []
    if ended:
        names.extend([INTRO, RESTART])
        if not arrivals:
            names.append(UPGRADE)
        names.append(SWAP)
    if arrivals:
        names.extend([FIT, UPGRADE, SWAP])
    require(names and [p["name"] for p in decision["phases"]] == names, text+"phase sequence")
    require(decision["limits"] == LIMITS, text+"changed native limits")
    admission = FIT if arrivals else RESTART
    for phase in decision["phases"]:
        name, c = phase["name"], Counter(phase["counts"])
        label = text+name
        require(c.keys() <= slots.COUNTS and all(type(v) is int and v >= 0 for v in c.values()),
                label+" invalid counters")
        resets, searches, commits = c["resets"], c["searches"], c["commits"]
        peak, debit, loops = c["peak_iterations"], c["peak_pass_debit"], c["iterations"]
        require(peak <= LIMITS["local_eta"] and peak <= loops <= peak*searches and
                debit <= min(loops, LIMITS["global_eta"]) and (not searches or resets),
                label+" migration budget")
        if name == SWAP:
            require(not searches and not resets and commits <= 1, label+" writeback")
            stats["slot_swap_skips"] += 1-commits
        else:
            require(commits <= searches, label+" commit without search")
        if name == INTRO:
            require(resets == bool(fragmented) and commits <= len(fragmented), label+" migration")
        elif name == UPGRADE:
            require(resets == bool(running) and commits <= LIMITS["upgrades"], label+" upgrades")
            stats["slot_upgrade_commits"] += commits
            stats["peak_upgrades"] = max(stats["peak_upgrades"], commits)
        elif name == admission:
            require(resets == bool(waiting or arrivals) and commits == len(launches) and
                    searches >= attempts and bool(searches) == bool(attempts), label+" admissions")
            stats["slot_fit_commits" if name == FIT else "slot_restart_commits"] += commits
            stats["peak_restart_trials"] = max(stats["peak_restart_trials"], len(launches & waiting))
        elif name == RESTART:
            require(not any(c.values()), label+" duplicate admission phase")
        stats["slot_budget_resets"] += resets
        stats["slot_searches"] += searches
        stats["slot_rhd_iterations"] += loops
        stats["peak_iterations"] = max(stats["peak_iterations"], peak)
        stats["peak_pass_debit"] = max(stats["peak_pass_debit"], debit)


class LaunchAudit:
    """Callback at the boundary where the pre/post slot tables and old waiting set are available."""
    def __init__(self, jobs, initial, period, mode, seconds, events):
        require(jobs.keys() == initial.keys() == seconds.keys() and
                all(type(v) is int and 1 <= v <= 3 for v in initial.values()), "Invalid priority labels")
        require(type(period) is int and period > 0 and mode in ORDERS and isinstance(events, list),
                "Invalid queue settings")
        self.jobs, self.initial, self.seconds = jobs, initial, seconds
        self.period, self.mode = period, mode
        self.events = deque(events)
        self.started = set()

    def __call__(self, decision, arrivals, ended, prior_wait, running, pending, partial, stats, context):
        tick = decision["round"]
        require(self.events, context+"missing queue log")
        event = self.events.popleft()
        retained = {j for row in decision["before"].values() for j in row if j} - ended
        require(retained <= running and not self.started.intersection(pending),
                context+"running job suspended")
        newcomers = running - retained
        require(not self.started.intersection(newcomers) and (newcomers | pending) == prior_wait | arrivals,
                context+"resumed or unaccounted job")
        ready = sorted(prior_wait | arrivals, key=lambda j:(self.jobs[j]["arrive_round"], j))
        levels = {j:max(1, self.initial[j] - (tick-self.jobs[j]["arrive_round"])//self.period) for j in ready}
        require(type(event["round"]) is int and event["round"] == tick and event["ready"] == ready and
                all(type(v) is int for v in event["levels"]) and event["levels"] == list(levels.values()),
                context+"queue membership, ordering or promotion")
        attempts, stop, backfills = reconstruct(ready, levels, self.seconds, self.mode, newcomers,
                                                prior_wait, len(retained))
        require(event["attempts"] == attempts and all(type(ok) is bool for _,ok in event["attempts"])
                and event["stop"] == stop, context+"wrong launch order, outcome or stop reason")
        phases(decision, arrivals, ended, prior_wait, running, partial, stats, len(attempts), newcomers, context)
        self.started.update(newcomers)
        stats["mq_new_starts"] += len(arrivals & newcomers)
        stats["mq_pending_starts"] += len(prior_wait & newcomers)
        stats["mq_backfill_starts"] += backfills
        stats["mq_tried"] += len(attempts)
        stats["mq_failed"] += len(attempts)-len(newcomers)
        stats["mq_stop_"+stop] += 1
        for j in newcomers:
            promoted = self.initial[j]-levels[j]
            stats["mq_level_%d_starts" % levels[j]] += 1
            stats["mq_promoted_starts"] += promoted > 0
            stats["mq_promotions"] += promoted

    def finish(self, stats, origin):
        for key in COUNTERS:
            stats.setdefault(key, 0)
        n = len(self.jobs)
        require(not self.events and self.started == self.jobs.keys() and not stats["slot_resumes"] and
                stats["slot_startups"] == stats["mq_new_starts"] + stats["mq_pending_starts"] ==
                stats["slot_restart_commits"] + stats["slot_fit_commits"] ==
                stats["mq_tried"] - stats["mq_failed"] ==
                sum(stats["mq_level_%d_starts" % i] for i in range(1,4)) == n, "Incomplete launch ledger")
        for j in self.jobs.values():
            require(j["start_time_s"] == origin + slots.PERIOD*j["arrive_round"] + j["queue_s"] and
                    j["completion_time_s"] > j["start_time_s"] and not j["remaining_iterations"],
                    "Job interrupted after launch or unfinished")


def fingerprints(path):
    return {**legacy.fingerprints(path), "queues.json":digest(path/"queues.json")}


def validate_manifest(cell, base, plan, info, files, joint):
    path = m.folder(base, cell)
    require(info["freeze_sha256"] == digest(base/"freeze.json") and
            read_json(path/"complete.json") == dict(run_sha256=files["run.json"],
                freeze_sha256=info["freeze_sha256"]), "Changed or unfinished replay")
    require(info["variant"] == cell.policy and info["mq_scenario"] == cell.scenario and
            info["mq_period"] == plan["periods"][cell.scenario] == SCENARIOS[cell.scenario] and
            info["policy"] == ("balance" if joint else "share") and
            info["execution_policy"] == ("active" if joint else "share"), "Incorrect MQ arm")
    require(info["levels_sha256"] == digest(base/"levels"/f"{cell.scenario}_s{cell.seed}.json") and
            info["queues_sha256"] == files["queues.json"] and
            info["slots_sha256"] == files["slots.jsonl.gz"], "Priority or slot digest mismatch")
    require("orders.json" not in files and "arrivals.json" not in files and
            ("bridge.json" in files) == ("targets.jsonl.gz" in files) == joint, "Unexpected policy hooks")
    require((info["mix"], info["load"], info["seed"], info["cpu"], info["ram"], info["supply"]) ==
            (30, 3, cell.seed, 6, 62.5, 1.1) and info["fast"] and not info["capped"] and
            info["catalog_sha256"] == digest(prior.CATALOG), "Unexpected workload or host profile")
    for name, key in ((m.hold.TRACE, "trace"), (m.hold.SPEC, "topology"), ("labels.json", "labels")):
        require(digest(m.source(base,cell)/name) == info[key+"_sha256"], "Changed "+name)


def inspect(cell, base, plan):
    path, src = m.folder(base, cell), m.source(base, cell)
    files = fingerprints(path)
    resource, order = cell.policy.split("_")
    joint = resource == "joint"
    run = load_run(path)
    validate_manifest(cell, base, plan, run.manifest, files, joint)
    nodes = topology(src/m.hold.SPEC)
    require(len(nodes) == 42 and sum(n for _, n in nodes.values()) == 128, "Changed cluster")
    require(run.origin == 300 and len(run.jobs) == 320 and not run.metrics["gpu_runtime_modules"],
            "Changed job population, clock or runtime")
    catalog, rates = read_json(prior.CATALOG), read_json(prior.ORACLE/"gpu_rates.json")
    check_jobs(run, primary.source_rows(src/m.hold.TRACE), nodes, read_json(src/"labels.json"), rates)
    initial = m.levels(base, cell)
    seconds = {j:expected(r, r["input_iter"]*r["batch"], rates, catalog, {}, 0)
               for j,r in run.jobs.items()}
    callback = LaunchAudit(run.jobs, initial, run.manifest["mq_period"], order, seconds,
                           read_json(path/"queues.json"))
    # Only phase semantics change. The slot verifier continues to reconstruct the complete
    # job ledger, lifetimes, progress, charges, node-by-node assignments and terminal state.
    with patch.object(slots, "phases", callback):
        stats = prior.native(path, run, nodes, rates, catalog)
    callback.finish(stats, run.origin)
    with gzip.open(path/"slots.jsonl.gz", "rb") as stream:
        decisions = list(map(loads, stream))
    stats.update(legacy.device_changes(decisions, nodes, run.jobs))
    prior.policy_checks(run.manifest["policy"], stats)
    require(not stats.get("priority_batches") and not stats.get("reordered_batches") and
            not stats["resume_type_changes"], "Additional order hook or unauthorized resume")
    if joint:
        bridge = read_json(path/"bridge.json")
        require(bridge["arm"] == "balance" and not bridge.get("orders") and not bridge.get("releases"),
                "Additional Priority or Release actions")
        stats.update(prior.exchange_totals("balance", bridge["moves"], stats, decisions, nodes, run.jobs))
    else:
        require(read_json(path/"policy.json") == {}, "Unexpected Share policy")
        prior.check_moves(path, run, stats, nodes)
    evidence = run.metrics["gpu_rounds_by_lookup"]
    condition = [signature(run.manifest, SCENARIO + SOURCES + ("seed", "labels_sha256")),
                 [(j, signature(r,INPUTS)) for j,r in sorted(run.jobs.items())]]
    row = dict(run=path.name, **cell._asdict(), jobs=len(run.jobs), rounds=run.metrics["rounds"],
               mq_period=run.manifest["mq_period"], levels_sha256=run.manifest["levels_sha256"],
               paired_sha256=legacy.checksum(condition), scheduler_s=run.metrics["schedule_total_wall_s"],
               exact_gpu_rounds=evidence.get("exact",0), fallback_gpu_rounds=evidence.get("native_fallback",0),
               **stats)
    timing(path, run, row, files)
    require(files == fingerprints(path), "Changed replay during audit")
    return row, files


def checked(cell, base, plan, context, resume):
    path = m.folder(base, cell)
    cache = base/"ledger_cache"/(path.name+".json")
    if resume and cache.is_file():
        item = read_json(cache)
        stored = item.pop("checksum", None)
        if (stored == legacy.checksum(item) and item["context"] == context and
                item["files"] == fingerprints(path) and item["row"]["run"] == path.name and
                all(item["row"][k] == v for k,v in cell._asdict().items())):
            return item["row"], item["files"]
    row, files = inspect(cell, base, plan)
    item = dict(context=context, row=row, files=files)
    write_json(cache, dict(checksum=legacy.checksum(item), **item))
    return row, files


def planned(plan):
    cells = tuple(m.cells(plan))
    wanted = {(s,n,r+"_"+o) for s in SCENARIOS for n in range(4601,4609)
              for r in ("share","joint") for o in ORDERS}
    require(plan["periods"] == SCENARIOS and len(cells) == len(wanted) and
            {(c.scenario,c.seed,c.policy) for c in cells} == wanted, "Incomplete MQ design")
    return cells


def paired(rows):
    inputs, labels = {}, {}
    for row in rows:
        group, seed = row["scenario"], row["seed"]
        if group in ("fast", "slow"):
            group = "balanced"
        require(inputs.setdefault(seed, row["paired_sha256"]) == row["paired_sha256"],
                "Workload or execution settings changed across arms")
        require(labels.setdefault((group,seed), row["levels_sha256"]) == row["levels_sha256"],
                "Initial priorities changed across arms or promotion intervals")


def audit(base, arena, workers=4, resume=False, partial_only=False):
    plan = m.verify(base, arena)
    cells = planned(plan)
    if partial_only:
        cells = [c for c in cells if (m.folder(base,c)/"complete.json").is_file()]
    else:
        require(set((base/"runs").iterdir()) == {m.folder(base,c) for c in cells},
                "Missing or unexpected run folder")
    context = dict(freeze_sha256=digest(base/"freeze.json"), auditors={k:prior.code(k) for k in MODULES},
                   catalog_sha256=digest(prior.CATALOG), rates_sha256=digest(prior.ORACLE/"gpu_rates.json"))
    require(context["rates_sha256"] == read_json(prior.ORACLE/"run.json")["gpu_rates_sha256"],
            "Changed GPU service table")
    one = partial(checked, base=base, plan=plan, context=context, resume=resume)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(one, cells))
    rows = [row for row,_ in pairs]
    files = {row["run"]:pins for row,pins in pairs}
    paired(rows)
    require(len(rows) == len(files) == len(cells) and m.verify(base, arena) == plan,
            "Audit coverage drift")
    totals = {k:sum(row[k] for row in rows) for k in COUNTERS if k.startswith("mq_")}
    result = dict(complete_matrix=not partial_only, **context, runs=len(rows), files=files,
                  jobs=sum(r["jobs"] for r in rows), rounds=sum(r["rounds"] for r in rows),
                  slot_resumes=sum(r["slot_resumes"] for r in rows), **totals,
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
    parser.add_argument("--resume", action="store_true", help="Reuse checksum-matched audit entries.")
    parser.add_argument("--partial", action="store_true", help="Cache completed runs without publishing an audit.")
    args = parser.parse_args()
    audit(args.base.resolve(), args.arena.resolve(), args.workers, args.resume, args.partial)
