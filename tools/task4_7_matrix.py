"""Frozen relative-response experiments. New work lives outside the Task 4.6 archive."""
from pathlib import Path
from typing import NamedTuple
from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task4_6_matrix import ARENA, SCENARIOS, code, hold
import task4_6_matrix as prior
import task4_7_holdout as fresh

BASE = ROOT / "results/task4_7"
PROTOCOL = ROOT / "docs/task4_7_protocol.md"
MODULES = ("task4_7_matrix","task4_7_holdout","task4_7_run","task4_7_policy","task4_4_host")
ABLATION_SEEDS = tuple(range(4601,4609))
HOLDOUT_SEEDS = tuple(range(4801,4809))
POLICIES = tuple("S"+str(i) for i in range(8))
REUSED = {"S0":"share_fifo","S6":"joint_short"}


class Cell(NamedTuple):
    stage: str
    group: str
    scenario: str
    seed: int
    policy: str


def settings(policy):
    require(policy in POLICIES, "Bad arm")
    return dict(active_cpu=policy in ("S4","S6","S7"), active_cache=policy in ("S5","S6","S7"),
                host_aware=policy in ("S3","S4","S5","S6","S7"),
                queue_mode="fifo" if policy in ("S0","S7") else "short")


def cells(plan=None):
    a = tuple(Cell("ablation","B",s,n,p) for s in SCENARIOS for n in ABLATION_SEEDS for p in POLICIES)
    b = tuple(Cell("holdout",g,s,n,p) for g in ("B","D") for s in SCENARIOS for n in HOLDOUT_SEEDS
              for p in REUSED)
    return a+b


def reused(c):
    return c.stage == "ablation" and c.policy in REUSED


def legacy(c):
    return prior.Cell(c.group,c.scenario,c.seed,REUSED[c.policy])


def folder(base,c):
    if reused(c):
        return prior.folder(prior.BASE, legacy(c))
    return base/"runs"/f"{c.stage}_{c.group}_{c.scenario}_s{c.seed}_{c.policy}"


def source(base,c):
    return prior.source(prior.BASE if c.stage=="ablation" else base/"holdout", c)


def level_path(base,c):
    if c.stage=="ablation":
        return prior.level_path(prior.BASE,c)
    return base/"holdout"/"levels"/f"{c.scenario}_s{c.seed}.json"


def levels(base,c):
    return read_json(level_path(base,c))


def design(base,arena,create=False):
    parent = prior.verify(prior.BASE,arena)
    sha = digest(prior.BASE/"freeze.json")
    review = read_json(prior.BASE/"audit.json")
    require(parent["seeds"]==list(ABLATION_SEEDS) and tuple(fresh.SEEDS)==HOLDOUT_SEEDS and
            review["complete_matrix"] and review["freeze_sha256"]==sha and
            review["csv_sha256"]==digest(prior.BASE/"audit.csv"), "Unverified prior design")
    old = {}
    for c in cells():
        if not reused(c):
            continue
        directory = folder(base,c)
        pins = review["files"][directory.name]
        require(all(digest(directory/f)==v for f,v in pins.items()), "Changed archive "+directory.name)
        old[directory.name] = pins["run.json"]
    inputs, labels = fresh.prepare(base/"holdout",arena,create=create)
    require(len(old)==48 and len(inputs)==8 and len(labels)==24 and
            not parent["inputs"].keys() & inputs.keys() and not parent["levels"].keys() & labels.keys(),
            "Incorrect reuse or input collision")
    fixed = {k:parent[k] for k in ("task37_sha256","matrix37_sha256","versions","official","oracle","jobs",
                                 "periods","scenarios")}
    return dict(**fixed, stage="host_ablation_holdout", cells=len(cells()), new_cells=240,
                ablation_seeds=list(ABLATION_SEEDS), holdout_seeds=list(HOLDOUT_SEEDS),
                groups=["B","D"], direct_only=["D"], actual_gpu_fraction=["B","D"],
                policies={p:settings(p) for p in POLICIES}, reused=old,
                inputs=parent["inputs"]|inputs, levels=parent["levels"]|labels,
                parent_sha256=sha, parent_audit_sha256=digest(prior.BASE/"audit.json"),
                modules=parent["modules"]|code(MODULES), protocol_sha256=digest(PROTOCOL),
                provenance_sha256=digest(base/"holdout"/"provenance.json"))


def prepare(base=BASE,arena=ARENA):
    base.mkdir(parents=True,exist_ok=True)
    require(not any((base/f).exists() for f in ("freeze.json","runs","holdout")), "Use a fresh base")
    plan = design(base,arena,create=True)
    (base/".gitignore").write_bytes(b"/runs/\n/logs/\n/ledger_cache/\n/progress/\n")
    write_json(base/"freeze.json",plan)
    return plan


def verify(base=BASE,arena=ARENA):
    plan=read_json(base/"freeze.json")
    require(plan==design(base,arena), "Changed freeze, upstream files or source")
    return plan
