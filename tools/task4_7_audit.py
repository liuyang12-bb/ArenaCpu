"""Task 4.7. Verify every launch, slot, quota, target and measured completion."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import gzip
from math import log
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_8_plan import Planner as TargetPlanner, Offer
from task4_4_audit import checksum
import task4_6_audit as prior
import task4_6_matrix as old
import task4_7_matrix as m

MODULES = ("task4_7_audit", "task4_7_matrix", "task4_7_holdout", "task3_8_plan", *prior.MODULES)
# Independent specification in order (active CPU, active cache, host forecast, queue).
SWITCHES = {
    "S0": (False, False, False, "fifo"),
    "S1": (False, False, False, "short"),
    "S2": (False, False, False, "short"),
    "S3": (False, False, True, "short"),
    "S4": (True, False, True, "short"),
    "S5": (False, True, True, "short"),
    "S6": (True, True, True, "short"),
    "S7": (True, True, True, "fifo"),
}
TOTALS = ("jobs", "rounds", "slot_resumes", "slot_charge_s", "slot_reconfig_s", "slot_gpu_rounds",
          "exact_gpu_rounds", "fallback_gpu_rounds", "fallback_targets", "uncached_direct",
          "uncached_fallback", "uncached_blocked", "uncached_unavailable", "lp_replayed",
          "lp_configurations", "cpu_changed_job_rounds", "ram_changed_job_rounds")


def switches(arm):
    return dict(zip(("active_cpu", "active_cache", "host_aware", "queue_mode"), SWITCHES[arm], strict=True))


class ContractReplay(prior.RelativePlanner):
    """Reconstruct the candidate axes, reusing only the frozen quota DP and grid."""
    def __init__(self, catalog, cpu, ram, move_ram, *, arm):
        require((cpu, ram, move_ram) == (6, 62.5, True), "Unexpected execution resources")
        self.cpu_enabled, self.cache_enabled = SWITCHES[arm][:2]
        super().__init__(catalog, cpu, ram, self.cache_enabled)

    def options(self, spec, reference):
        if not (self.cpu_enabled or self.cache_enabled):
            return [(*reference, 0.)]
        width = spec[0]
        cores = [v * width for v in self.cores] if self.cpu_enabled else [reference[0]]
        memory = [v * width for v in self.memory] if self.cache_enabled else [reference[1]]
        equal = self.rate(spec, *reference)
        choices = []
        for cpu in cores:
            for ram in memory:
                speed = self.rate(spec, cpu, ram)
                if speed < .8 * equal - 1e-10:
                    continue
                if any(m <= ram and v >= speed - 1e-10 for _, m, v in choices):
                    continue
                choices.append((cpu, ram, speed))
        return [(c, r, log(v/equal)) for c,r,v in choices]


class TargetReplay(TargetPlanner):
    """Rebuild B/D offers from official rates. S2 predicts GPU-only progress."""
    def __init__(self, nodes, rates, catalog, aware):
        super().__init__(nodes, rates, catalog, 6, "shared")
        self.aware = aware

    def choices(self, job):
        model, template = job["model_key"], job["template"]
        if (model, template) not in self.demand:
            f = 1.
            if self.aware:
                f = prior.factor(self.catalog["cpu_per_gpu"], self.catalog["ram_gb_per_gpu"],
                                 self.catalog["templates"][template]["fractions"], 6, 62.5)
            table = self.rates[model]
            feasible = [(g, n, table[k][0]) for g in self.cards for n in (1, 2, 4, 8, 16)
                        if n <= self.cards[g] and (k := prior.device(g, n)) in table]
            options = [Offer(g, n, 6, 1, rate*f) for g, n, rate in feasible]
            self.demand[model, template] = options, max(rate for _, n, rate in feasible if n == 1)
        return self.demand[model, template]


def replay_targets(path, jobs, nodes, rates, catalog, aware):
    """Re-solve at every non-empty arrival/completion event using the frozen LP and packer."""
    planner = TargetReplay(nodes, rates, catalog, aware)
    ordered = sorted(jobs)
    with gzip.open(path / "targets.jsonl.gz", "rb") as f:
        targets = {event["round"]:event["targets"] for event in map(loads, f)}
    previous = {}
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        for row in map(loads, stream):
            tick = row["round"]
            current = {x["job"]:x for x in row["running"]}
            active = current.keys() | set(row["pending"])
            if active and (previous.keys()-active or any(jobs[j]["arrive_round"] == tick for j in active)):
                state = {j:dict(jobs[j], remaining_iterations=current[j]["remaining_iterations"]
                                if j in current else float(jobs[j]["input_iter"])) for j in ordered if j in active}
                plan = planner.plan(state, previous, tick)
                expected = {j:list(v[:2]) for j,v in plan.items()}
                require(targets.pop(tick, None) == expected, f"LP targets differ at round {tick}")
            previous = {j:(x["gpu"], sum(k for _,k,*_ in x["nodes"]), tuple(sorted(n[0] for n in x["nodes"])))
                        for j,x in current.items()}
    require(not targets and read_json(path / "bridge.json")["lp"] == planner.stats,
            "LP decision coverage or solve diagnostics differ")
    return planner.stats["solves"], planner.stats["configurations"]


def verify_arm(c, base, plan, tables, path, src, cfg):
    """Apply the 4.6 execution checks with the exact 4.7 queue, paths and quota axes."""
    joint = c.policy not in ("S0", "S1")
    # In 4.6 the resource arm was inferred by equality with "joint_short".
    # In 4.7 resource decisions and the launch order are separate dimensions.
    policy = "joint_short" if joint else "share_fifo"
    role = old.Cell(c.group, c.scenario, c.seed, policy)
    labels = m.level_path(base, c)
    paths = SimpleNamespace(folder=lambda *_:path, source=lambda *_:src, level_path=lambda *_:labels,
                            levels=lambda *_:read_json(labels), hold=m.hold)
    validate = prior.validate_manifest
    launch = prior.queue.LaunchAudit

    def order(jobs, levels, period, inherited_mode, seconds, events):
        return launch(jobs, levels, period, cfg["queue_mode"], seconds, events)

    def check(_, base, plan, info, files, active):
        require(active == joint and info["stage"] == c.stage and info["variant"] == info["arm"] == c.policy
                and all(info[k] == v and type(info[k]) == type(v) for k,v in cfg.items()),
                "Wrong intervention or queue switches")
        # Legacy validation expects (group,scenario,seed,variant). All intervention-specific
        # manifest fields, including the real variant, are checked above.
        validate(old.Cell(c.group,c.scenario,c.seed,c.policy), base, plan, info, files, active)

    with patch.object(prior, "m", paths), patch.object(prior, "validate_manifest", check), \
            patch.object(prior.queue, "LaunchAudit", order), \
            patch.object(prior, "RelativePlanner", partial(ContractReplay, arm=c.policy)):
        return prior.inspect(role, base, plan, tables)


@lru_cache(maxsize=1)
def archived(parent, audit_hash):
    require(parent == digest(old.BASE/"freeze.json") and audit_hash == digest(old.BASE/"audit.json"),
            "Changed Task 4.6 archive")
    return read_json(old.BASE/"freeze.json"), read_json(old.BASE/"audit.json")["files"]


def inspect(c, base, plan, tables):
    path, src = m.folder(base,c), m.source(base,c)
    cfg = switches(c.policy)
    require(plan["policies"][c.policy] == cfg, "Unexpected treatment definition")
    if m.reused(c):
        original, pins = archived(plan["parent_sha256"], plan["parent_audit_sha256"])
        role = old.Cell(c.group,c.scenario,c.seed,{"S0":"share_fifo","S6":"joint_short"}[c.policy])
        require(role == m.legacy(c) and path == old.folder(old.BASE, role), "Incorrect archive")
        row, files = prior.inspect(role, old.BASE, original, tables)
        require(files == pins[path.name] and files["run.json"] == plan["reused"][path.name],
                "Changed archived replay")
    else:
        row, files = verify_arm(c, base, plan, tables, path, src, cfg)
    require(row["relative_host"] and row["direct_only"] == (c.group == "D") and
            row["levels_sha256"] == plan["levels"][m.level_path(base,c).name] and
            (cfg["active_cpu"] or not row["cpu_changed_job_rounds"]) and
            (cfg["active_cache"] or not row["ram_changed_job_rounds"]), "Disabled quota or model mismatch")
    solves = configurations = 0
    if c.policy not in ("S0", "S1"):
        rates = prior.available(tables, c.group == "D")
        nodes = topology(src/m.hold.SPEC)
        solves, configurations = replay_targets(path, load_run(path).jobs, nodes, rates,
                                                  read_json(prior.actions.CATALOG), cfg["host_aware"])
        require(solves == row["planned_events"] > 0, "Mismatched number of LP solves")
    row.update(c._asdict(), **cfg, reused=m.reused(c), lp_replayed=solves, lp_configurations=configurations)
    require(files == prior.queue.fingerprints(path), "Records changed during LP verification")
    return row, files


def checked(c, *, base, plan, context, tables, resume):
    path = m.folder(base,c)
    cache = base/"ledger_cache"/(path.name+".json")
    if resume and cache.is_file():
        item = read_json(cache)
        if (item.pop("checksum", None) == checksum(item) and item["context"] == context and
                item["files"] == prior.queue.fingerprints(path) and item["row"]["run"] == path.name and
                all(item["row"][k] == v for k,v in c._asdict().items())):
            return item["row"], item["files"]
    try:
        row, files = inspect(c, base, plan, tables)
    except Exception as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    item = dict(context=context, row=row, files=files)
    write_json(cache, dict(checksum=checksum(item), **item))
    return row, files


def planned(base, plan, partial_only):
    cells = m.cells(plan)
    scenarios = ("balanced", "ordinary", "high")
    expected = {("ablation", "B", s, n, p) for s in scenarios for n in range(4601,4609) for p in SWITCHES}
    expected.update(("holdout", g, s, n, p) for g in ("B","D") for s in scenarios
                    for n in range(4801,4809) for p in ("S0","S6"))
    require(len(cells)==len(expected)==288 and set(cells)==expected, "Incomplete or duplicate design")
    require(all(m.reused(c) == (c.stage=="ablation" and c.policy in ("S0","S6")) for c in cells),
            "Unexpected archive reuse")
    fresh = {m.folder(base,c) for c in cells if not m.reused(c)}
    require(len(fresh)==240 and plan["new_cells"]==240 and plan["cells"]==288, "Unexpected replay count")
    if partial_only:
        return [c for c in cells if (m.folder(base,c)/"complete.json").is_file()]
    require(fresh == set((base/"runs").iterdir()), "Missing or unexpected physical runs")
    return cells


def aggregate(rows):
    return dict(runs=len(rows), **{k:sum(r[k] for r in rows) for k in TOTALS})


def audit(base=m.BASE, arena=m.ARENA, workers=2, resume=False, partial_only=False):
    plan = m.verify(base, arena)
    cells = planned(base, plan, partial_only)
    tables = prior.verified_rates(arena)
    context = dict(freeze_sha256=digest(base/"freeze.json"), auditors=m.code(MODULES),
                   catalog_sha256=digest(prior.actions.CATALOG),
                   rates_sha256=digest(prior.actions.ORACLE/"gpu_rates.json"),
                   verified_layouts={k:dict(total=len(v), direct=sum(x[1] for x in v.values()))
                                     for k,v in tables.items()})
    one = partial(checked, base=base, plan=plan, context=context, tables=tables, resume=resume)
    if workers == 1:
        pairs = list(map(one, cells))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(one, cells))
    rows = [r for r,_ in pairs]
    files = {r["run"]:pins for r,pins in pairs}
    prior.queue.paired(rows)
    require(len(rows) == len(files) == len(cells) and m.verify(base,arena) == plan, "Coverage drift")
    stages = {stage:{g:aggregate([r for r in rows if r["stage"] == stage and r["group"] == g])
                     for g in groups} for stage,groups in (("ablation","B"),("holdout","BD"))}
    groups = {g:aggregate([r for r in rows if r["group"] == g]) for g in "BD"}
    counters = {k:sum(r[k] for r in rows) for k in prior.queue.COUNTERS if k.startswith("mq_")}
    result = dict(complete_matrix=not partial_only, files=files, groups=groups, stages=stages, **context,
                  reused=sum(r["reused"] for r in rows), new_runs=sum(not r["reused"] for r in rows),
                  **aggregate(rows), **counters, budget_violations=0, rate_mismatches=0)
    if not partial_only:
        fields = dict.fromkeys(k for row in rows for k in row)
        write_csv(base/"audit.csv", [fields | row for row in rows])
        result["csv_sha256"] = digest(base/"audit.csv")
        write_json(base/"audit.json", result)
    print("Partial cache" if partial_only else "Full audit", len(rows), "runs,", result["jobs"],
          "jobs,", result["rounds"], "rounds,", result["lp_replayed"], "LP solves", flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=m.BASE)
    p.add_argument("--arena", type=Path, default=m.ARENA)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="Require matching files and code before cache reuse")
    p.add_argument("--partial", action="store_true", help="Cache completed runs without certifying the matrix")
    args = p.parse_args()
    audit(args.base.resolve(), args.arena.resolve(), args.workers, args.resume, args.partial)
