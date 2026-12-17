"""Pin the Task 4.6 factorial comparison on the same directly supported requests."""
import argparse
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_3_audit import ORACLE, load_rates, model, source_rows
from task4_5_matrix import ARENA, SEEDS, code, hold
import task4_5_matrix as old

BASE = ROOT / "results/task4_6"
GROUPS = ("D", "A", "B", "C")
SCENARIOS = ("balanced", "ordinary", "high")
PERIODS = dict.fromkeys(SCENARIOS, 12)
POLICIES = ("share_fifo", "joint_short")
MODULES = ("task4_6_matrix", "task4_6_model", "task4_6_run", "task4_6_fast")


class Cell(NamedTuple):
    group: str
    scenario: str
    seed: int
    policy: str


def cells(plan=None):
    axes = ((GROUPS, SCENARIOS, SEEDS, POLICIES) if plan is None else
            tuple(plan[name] for name in ("groups", "scenarios", "seeds", "policies")))
    groups, scenarios, seeds, policies = axes
    return tuple(Cell(g, s, n, p) for g in groups for s in scenarios for n in seeds for p in policies)


def folder(base, c):
    return base / "runs" / f"{c.group}_{c.scenario}_s{c.seed}_{c.policy}"


def source(base, c):
    return base / "inputs" / f"m30_l3_s{c.seed}"


def level_path(base, c):
    return old.level_path(old.BASE, c)


def levels(base, c):
    return read_json(level_path(base, c))


def transform(src, meta, rates):
    """Change only unsupported four-card requests. Preserve clocks even when cost changes."""
    require(meta == read_json(src / "meta.json") and meta["jobs"] == 320 and
            all(digest(src / f) == meta[k + "_sha256"] for f, k in
                ((hold.TRACE, "trace"), (hold.SPEC, "topology"), ("labels.json", "labels"))),
            "Changed parent inputs " + src.name)
    raw = source_rows(src / hold.TRACE)
    limits = dict(topology(src / hold.SPEC).values())
    changed = Counter()
    cost = 0
    for row in raw:
        gpu = row["gpu_type"]
        table = rates[model(row)]

        def rate(n):
            w = min(n, limits[gpu])
            h, rem = divmod(n, w)
            require(not rem, "Uneven compact layout")
            return table[f"{h}_{gpu}_{h}_n_{w}_d"]

        cards = int(row["num_gpu"])
        speed, exact = rate(cards)
        if not exact:
            require(cards == 4, "Unexpected unsupported request")
            changed[model(row) + "/" + gpu] += 1
            row["num_gpu"], cards = "2", 2
            speed, exact = rate(cards)
        require(exact and speed > 0, "No direct reference for " + row["job_id"])
        cost += cards * round(1000 * int(row["batch_size"]) / speed) * (int(row["num_iteration"]) // 5)
    counts = Counter(r["num_gpu"] for r in raw)
    require(sum(changed.values()) == meta["reference_fallback"] == 36 and len(changed) == 3 and
            counts == {"1": 96, "2": 164, "4": 60}, "Unexpected request distribution")
    blobs = {hold.TRACE: hold.as_csv(raw), hold.SPEC: (src / hold.SPEC).read_bytes(),
             "labels.json": (src / "labels.json").read_bytes()}
    info = dict(meta, cards=dict(counts), reference_fallback=0, cost_gpu_ms=cost,
                realized_load=cost / (128 * 300000 * meta["rounds"]),
                trace_sha256=hold.fingerprint(blobs[hold.TRACE]), parent_trace_sha256=meta["trace_sha256"],
                parent_realized_load=meta["realized_load"], changed_requests=dict(changed))
    return blobs, info


def design(base, arena, create=False):
    parent = read_json(old.BASE / "freeze.json")
    oracle, rates = load_rates(arena, ORACLE)
    require(parent["seeds"] == list(SEEDS) and parent["jobs"] == 320 and parent["oracle"] == oracle and
            code(parent["modules"]) == parent["modules"] and
            all(digest(arena / name) == sha for name, sha in parent["official"].items()),
            "Changed Task 4.5 source or GPU oracle")
    keys = ("seeds", "task37_sha256", "matrix37_sha256", "versions", "official", "oracle", "jobs")
    plan = {k: parent[k] for k in keys}
    plan.update(stage="direct_requests", groups=list(GROUPS), scenarios=list(SCENARIOS),
                policies=list(POLICIES), periods=PERIODS, cells=len(cells()), inputs={}, levels={},
                modules=parent["modules"] | code(MODULES), parent_sha256=digest(old.BASE / "freeze.json"),
                direct_only=["C", "D"], actual_gpu_fraction=["B", "D"])
    require(len(cells(plan)) == 192, "Unexpected Task 4.6 matrix")
    for seed in SEEDS:
        for scenario in SCENARIOS:
            c = Cell("D", scenario, seed, "share_fifo")
            path = level_path(base, c)
            require(levels(base, c) == old.generate(scenario, seed) and
                    digest(path) == parent["levels"][path.name], "Changed initial priorities")
            plan["levels"][path.name] = parent["levels"][path.name]
        src, dst = old.source(old.BASE, c), source(base, c)
        blobs, info = transform(src, parent["inputs"][src.name], rates)
        if create:
            dst.mkdir(parents=True)
            for name, payload in blobs.items():
                (dst / name).write_bytes(payload)
            write_json(dst / "meta.json", info)
        require(read_json(dst / "meta.json") == info and
                all((dst / k).read_bytes() == v for k, v in blobs.items()), "Changed inputs " + dst.name)
        plan["inputs"][dst.name] = info
    return plan


def prepare(base=BASE, arena=ARENA):
    require(not any((base / k).exists() for k in ("freeze.json", "inputs", "runs")),
            "Use a fresh Task 4.6 directory")
    plan = design(base, arena, create=True)
    (base / ".gitignore").write_bytes(b"/runs/\n/logs/\n/ledger_cache/\n")
    write_json(base / "freeze.json", plan)
    return plan


freeze = prepare


def verify(base=BASE, arena=ARENA):
    plan = read_json(base / "freeze.json")
    require(plan == design(base, arena), "Task 4.6 code, source data or frozen design changed")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    args = parser.parse_args()
    action = prepare if args.action == "prepare" else verify
    print(action(args.base.resolve(), args.arena.resolve())["cells"], "scheduled replays")
