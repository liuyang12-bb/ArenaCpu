"""Verify the four Task 4.6 arms independently of the simulation adapters."""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from math import log2
from pathlib import Path
from unittest.mock import patch

import inspect_prof_database as artifact
from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_analysis import INPUTS, SCENARIO, SOURCES, load_run, signature, measure
from task3_1_audit import require
from task3_2_allocate import Planner
from task3_2_audit import HostAudit
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_7_audit import check_jobs, primary
import task3_9_audit as native
import task3_9_slots as slots
import task4_2_audit as actions
from task4_3_analysis import timing
from task4_4_audit import checksum, device_changes
import task4_5_audit as queue
import task4_6_matrix as m

MODULES = ("task4_6_audit", "task4_6_matrix", "inspect_prof_database", *queue.MODULES)
SIZES = {"moe": ("690M", "1.3B", "2.4B", "10B", "27B", "70B"),
         "bert": ("760M", "1.3B", "2.6B", "6.7B", "15B", "39B"),
         "wide_resnet": ("500M", "1B", "2B", "4B", "6.8B", "13B")}
MODELS = ("moe_690M_256", "bert_760M_128", "wide_resnet_500M_256")
CAP = {"a100": 4, "v100": 16, "a40": 2, "a10": 2}
POWERS = (1, 2, 4, 8, 16)


def device(gpu, n, width=None):
    width = width or min(CAP[gpu], n)
    h, rem = divmod(n, width)
    require(not rem and width <= CAP[gpu], "Unsupported layout")
    return f"{h}_{gpu}_{h}_n_{width}_d"


def lookup(db, model, gpu, n, width):
    """Reconstruct Arena's force_opt result, including the TWO different roundings."""
    family, size, batch = model.rsplit("_", 2)
    batch = int(batch)
    key = device(gpu, n, width)
    compact = device(gpu, n)
    factor = 1.
    direct = key in db[model]
    if direct:
        t = db[model][key]
    elif compact in db[model]:
        t = db[model][compact]
        factor = .9 ** int(log2(min(CAP[gpu], n) // width))
    else:
        larger = SIZES[family][SIZES[family].index(size)+1:]
        for step, name in enumerate(larger, 1):
            table = db.get(f"{family}_{name}_{batch}", {})
            if key in table:
                t = table[key]
                factor = 1.8 ** step
                break
        else:
            return None
    if not 0 < t <= 300:
        return None
    speed = round(batch / t, 3) * factor
    return [batch / round(batch / speed, 3), direct] if speed > 0 else None


def verified_rates(arena):
    # load_official checks the file SHA-256, opcode whitelist and framing before loading.
    with patch.object(artifact, "ARENA", arena):
        raw, _ = artifact.load_official(artifact.PRIMARY)
    _, cached = primary.load_rates(arena, primary.ORACLE)
    tables = {}
    for model in MODELS:
        entries = {}
        for gpu, cap in CAP.items():
            for count in POWERS:
                for width in POWERS:
                    if width <= min(count, cap):
                        rec = lookup(raw["optimal"], model, gpu, count, width)
                        if rec is not None:
                            entries[device(gpu, count, width)] = rec
        require(entries == cached[model], "GPU oracle differs from the pinned pickle for " + model)
        tables[model] = entries
    return tables


def available(tables, strict):
    return {model: {k: v for k, v in entries.items() if not strict or v[1]}
            for model, entries in tables.items()}


def factor(cores, memory, profile, cpu, ram):
    i = bisect_right(cores, cpu + 1e-9) - 1
    j = bisect_right(memory, ram + 1e-9) - 1
    require(i >= 0 and j >= 0 and 0 < profile[i][j] <= 1, "Invalid host response")
    return profile[i][j]


def nominal(job, rates, catalog, relative):
    """Service estimate used only for ordering within one priority level."""
    profile = catalog["templates"][job["template"]]["fractions"]
    f = factor(catalog["cpu_per_gpu"], catalog["ram_gb_per_gpu"], profile, 6, 62.5)
    best = max(rates[job["model_key"]][device(g, 1)][0] for g in CAP
               if device(g, 1) in rates[job["model_key"]])
    speed = best*f if relative else min(best, job["k_samples_per_s"]*f/job["requested_gpus"])
    return job["input_iter"] * job["batch"] / speed


class Supply:
    """Recompute host limits from the final quotas without using executor logic."""
    cpu, ram = 6, 62.5

    def __init__(self, nodes, catalog, rates, relative):
        self.nodes, self.catalog, self.rates, self.relative = nodes, catalog, rates, relative

    def node_share(self, capacity, occupied, k):
        return k*capacity/occupied*self.cpu, k*capacity/occupied*self.ram

    def limit(self, job, placements):
        cat = self.catalog
        curve = cat["templates"][job["template"]]["fractions"]
        f = min(factor(cat["cpu_per_gpu"], cat["ram_gb_per_gpu"], curve, c/k, r/k)
                for _, k, c, r in placements)
        n = sum(k for _, k, _, _ in placements)
        if self.relative:
            node, width, _, _ = placements[0]
            key = device(self.nodes[node][0], n, width)
            return self.rates[job["model_key"]][key][0]*f
        return job["k_samples_per_s"] * n / job["requested_gpus"] * f


class HostVerifier(HostAudit):
    def __init__(self, run, nodes, catalog, rates, *, relative):
        super().__init__(run, nodes, catalog, rates)
        self.host = Supply(nodes, catalog, rates, relative)


class RelativePlanner(Planner):
    """Replay the frozen quota optimization using the B/D response."""
    def rate(self, spec, cpu, ram):
        k, template, _, gpu = spec
        return gpu * factor(self.cores, self.memory, self.responses[template], cpu/k, ram/k)


def validate_manifest(c, base, plan, info, files, joint):
    path = m.folder(base, c)
    require(info["freeze_sha256"] == digest(base / "freeze.json") and
            read_json(path / "complete.json") == dict(run_sha256=files["run.json"],
                freeze_sha256=info["freeze_sha256"]), "Changed or unfinished replay")
    require(signature(info, ("group", "mq_scenario", "seed", "variant")) == tuple(c) and
            info["mq_period"] == plan["periods"][c.scenario] == 12 and
            info["policy"] == ("balance" if joint else "share") and
            info["execution_policy"] == ("active" if joint else "share"), "Incorrect arm")
    require(info["levels_sha256"] == plan["levels"][m.level_path(base, c).name] and
            info["queues_sha256"] == files["queues.json"] and
            info["slots_sha256"] == files["slots.jsonl.gz"], "Priority or slot digest mismatch")
    require("orders.json" not in files and "arrivals.json" not in files and
            ("bridge.json" in files) == ("targets.jsonl.gz" in files) == joint, "Unexpected policy hooks")
    meta = plan["inputs"][m.source(base, c).name]
    require(all(info[key] == meta[key] for key in ("rounds", "trace_sha256", "topology_sha256",
                                                   "labels_sha256", "mix", "load", "seed")) and
            all(info[key] == plan["oracle"][key] for key in ("arena_commit", "arena_db_sha256",
                                                              "catalog_sha256")), "Changed input or oracle")
    require((info["mix"], info["load"], info["cpu"], info["ram"], info["supply"]) ==
            (30, 3, 6, 62.5, 1.0 if c.group in ("B", "D") else 1.1) and
            info["fast"] and not info["capped"] and info["input_map"] == "cards" and
            info["overhead"] == "arena" and info["skip_rounds"] == 0, "Changed execution settings")
    strict = c.group in ("C", "D")
    response = "actual_gpu_fraction" if c.group in ("B", "D") else "request_scaled"
    history = info["uncached_db_queries"]
    require(info["direct_only"] is strict and info["host_response"] == response and
            type(info["extra_indexes"]) is bool and history.keys() <= {"blocked", "direct", "fallback", "unavailable"}
            and all(type(v) is int and v >= 0 for v in history.values()) and history.get("direct", 0) > 0 and
            not history.get("fallback" if strict else "blocked", 0), "Incorrect lookup mode or counters")


def inspect(c, base, plan, tables):
    path, src = m.folder(base, c), m.source(base, c)
    files = queue.fingerprints(path)
    run = load_run(path)
    joint, relative, strict = c.policy == "joint_short", c.group in ("B", "D"), c.group in ("C", "D")
    validate_manifest(c, base, plan, run.manifest, files, joint)
    nodes = topology(src / m.hold.SPEC)
    require(dict(nodes.values()) == CAP and len(nodes) == 42 and sum(n for _, n in nodes.values()) == 128,
            "Unexpected GPU topology")
    require(run.origin == 300 and len(run.jobs) == 320 and not run.metrics["gpu_runtime_modules"],
            "Changed clock, jobs or runtime")
    rates = available(tables, strict)
    catalog = read_json(actions.CATALOG)
    rows = primary.source_rows(src / m.hold.TRACE)
    check_jobs(run, rows, nodes, read_json(src / "labels.json"), rates)
    require(all(r["reference_source"] == "requested_official_exact" for r in run.jobs.values()),
            "Inexact initial reference")
    seconds = {name: nominal(job, rates, catalog, relative) for name, job in run.jobs.items()}
    callback = queue.LaunchAudit(run.jobs, m.levels(base, c), 12, c.policy.split("_")[1], seconds,
                                 read_json(path / "queues.json"))
    original = native.check_targets

    def targets(row, choices, shape):
        counts = original(row, choices, shape)
        for alias, (gpu, n) in choices["targets"].items():
            rec = rates[run.jobs[alias]["model_key"]].get(device(gpu, n))
            require(rec is not None, "Unverified LP target " + alias)
            counts["fallback_targets"] += not rec[1]
        return counts

    # Existing verifiers replay slot deltas, native budgets, waiting lists, work, node
    # limits, effective rates and migration fees. Only their model/queue hooks vary.
    with patch.object(slots, "phases", callback), patch.object(native, "check_targets", targets), \
            patch.object(native, "Planner", RelativePlanner if relative else Planner), \
            patch.object(native, "HostAudit", partial(HostVerifier, relative=relative)):
        stats = native.native(path, run, nodes, rates, catalog)
    callback.finish(stats, run.origin)
    with gzip.open(path / "slots.jsonl.gz", "rb") as stream:
        decisions = list(map(loads, stream))
    stats.update(device_changes(decisions, nodes, run.jobs))
    actions.policy_checks(run.manifest["policy"], stats)
    require(not stats.get("priority_batches") and not stats.get("reordered_batches") and
            not stats["resume_type_changes"], "Additional order hook or unauthorized resume")
    if joint:
        bridge = read_json(path / "bridge.json")
        require(bridge["arm"] == "balance" and not bridge.get("orders") and not bridge.get("releases"),
                "Additional priority or release actions")
        stats.update(actions.exchange_totals("balance", bridge["moves"], stats, decisions, nodes, run.jobs))
    else:
        require(read_json(path / "policy.json") == {}, "Unexpected Share policy")
        actions.check_moves(path, run, stats, nodes)
    evidence = run.metrics["gpu_rounds_by_lookup"]
    stats.setdefault("fallback_targets", 0)
    exact, fallback = evidence.get("exact", 0), evidence.get("native_fallback", 0)
    require(exact + fallback == stats["slot_gpu_rounds"] and
            (not strict or fallback == stats["fallback_targets"] == 0), "Non-direct placement or target")
    # Supply and k are derived from the treatment. Validate both above, then exclude
    # only those two values from the cross-treatment input signature.
    settings = tuple(k for k in SCENARIO if k != "supply") + SOURCES + ("seed", "labels_sha256", "extra_indexes")
    fields = tuple(k for k in INPUTS if k != "k_samples_per_s")
    conditions = [signature(run.manifest, settings),
                  [(j, signature(r, fields)) for j, r in sorted(run.jobs.items())]]
    metrics = measure(list(run.jobs.values()))
    queries = run.manifest["uncached_db_queries"]
    row = dict(run=path.name, **c._asdict(), jobs=len(run.jobs), rounds=run.metrics["rounds"],
               mq_period=12, levels_sha256=run.manifest["levels_sha256"], paired_sha256=checksum(conditions),
               scheduler_s=run.metrics["schedule_total_wall_s"], exact_gpu_rounds=exact,
               fallback_gpu_rounds=fallback, direct_only=strict, relative_host=relative,
               uncached_direct=queries["direct"], uncached_fallback=queries.get("fallback", 0),
               uncached_blocked=queries.get("blocked", 0), uncached_unavailable=queries.get("unavailable", 0),
               **{k: metrics[k] for k in ("mean_jct_s", "p95_jct_s", "mean_queue_s")}, **stats)
    timing(path, run, row, files)
    require(files == queue.fingerprints(path), "Replay changed during audit")
    return row, files


def checked(c, *, base, plan, context, tables, resume):
    path = m.folder(base, c)
    cache = base / "ledger_cache" / (path.name + ".json")
    if resume and cache.is_file():
        item = read_json(cache)
        stored = item.pop("checksum", None)
        if (stored == checksum(item) and item["context"] == context and
                item["files"] == queue.fingerprints(path) and item["row"]["run"] == path.name and
                all(item["row"][k] == v for k, v in c._asdict().items())):
            return item["row"], item["files"]
    try:
        row, files = inspect(c, base, plan, tables)
    except Exception as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    item = dict(context=context, row=row, files=files)
    write_json(cache, dict(checksum=checksum(item), **item))
    return row, files


def audit(base=m.BASE, arena=m.ARENA, workers=4, resume=False, partial_only=False):
    plan = m.verify(base, arena)
    cells = m.cells(plan)
    wanted = {(g, s, n, p) for g in "ABCD" for s in ("balanced", "ordinary", "high")
              for n in range(4601, 4609) for p in ("share_fifo", "joint_short")}
    require(len(cells) == len(wanted) and set(cells) == wanted, "Incorrect design")
    if partial_only:
        cells = [c for c in cells if (m.folder(base, c) / "complete.json").is_file()]
    else:
        require(set((base / "runs").iterdir()) == {m.folder(base, c) for c in cells},
                "Missing or unexpected run folder")
    tables = verified_rates(arena)
    context = dict(freeze_sha256=digest(base / "freeze.json"), auditors=m.code(MODULES),
                   catalog_sha256=digest(actions.CATALOG), rates_sha256=digest(actions.ORACLE / "gpu_rates.json"),
                   verified_layouts={k: dict(total=len(v), direct=sum(rec[1] for rec in v.values()))
                                     for k, v in tables.items()})
    one = partial(checked, base=base, plan=plan, context=context, tables=tables, resume=resume)
    if workers == 1:
        pairs = list(map(one, cells))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(one, cells))
    rows = [row for row, _ in pairs]
    files = {row["run"]: pins for row, pins in pairs}
    queue.paired(rows)
    require(len(rows) == len(files) == len(cells) and m.verify(base, arena) == plan, "Audit coverage drift")
    sums = ("jobs", "rounds", "slot_resumes", "slot_charge_s", "slot_reconfig_s", "slot_gpu_rounds",
            "exact_gpu_rounds", "fallback_gpu_rounds", "fallback_targets", "uncached_direct",
            "uncached_fallback", "uncached_blocked", "uncached_unavailable")
    totals = {k: sum(row[k] for row in rows) for k in queue.COUNTERS if k.startswith("mq_")}
    groups = {}
    for g in "ABCD":
        subset = [r for r in rows if r["group"] == g]
        groups[g] = dict(runs=len(subset), **{k: sum(r[k] for r in subset) for k in sums})
    result = dict(complete_matrix=not partial_only, runs=len(rows), files=files, groups=groups,
                  **context, **totals, **{k: sum(r[k] for r in rows) for k in sums},
                  budget_violations=0, rate_mismatches=0)
    if not partial_only:
        fields = dict.fromkeys(k for row in rows for k in row)
        write_csv(base / "audit.csv", [fields | row for row in rows])
        result["csv_sha256"] = digest(base / "audit.csv")
        write_json(base / "audit.json", result)
    print("Partial cache" if partial_only else "Full audit", len(rows), "runs",
          result["jobs"], "jobs", result["rounds"], "rounds", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=m.BASE)
    parser.add_argument("--arena", type=Path, default=m.ARENA)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse checksum-matched entries.")
    parser.add_argument("--partial", action="store_true", help="Cache verified runs without certifying the matrix.")
    args = parser.parse_args()
    audit(args.base.resolve(), args.arena.resolve(), args.workers, args.resume, args.partial)
