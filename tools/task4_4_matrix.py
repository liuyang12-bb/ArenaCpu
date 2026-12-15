"""Pin the 4.3 continuous windows, three archived arms, and 4.4 ablations."""
from pathlib import Path
from task2_8_prepare import ROOT, read_json, write_json, digest
from task3_1_audit import require
import task4_3_matrix as old
import task4_3_order_only as order
from task4_3_matrix import ARENA, Cell, hold

BASE = ROOT/"results/task4_4"
A = ("share","order_only","arrival","both","resource","resource_restart","resource_arrival","priority")
HOST = ("no_cpu","no_cache","no_host")
GPU = ("no_preview","no_cross","no_transfer")
B = HOST + GPU
REUSED = ("share","order_only","priority")
SEEDS = tuple(range(4601,4609))


def flags(arm):
    i = 7 if arm in B else A.index(arm)
    return tuple(bool(i & n) for n in (4,2,1))


def cells(plan):
    return tuple(Cell(30,3,6,s,arm) for s in plan["seeds"] for arm in plan["policies"])


def folder(base,c):
    if c.policy in ("share","priority"):
        return old.folder(old.BASE,c)
    if c.policy == "order_only":
        return order.path(order.BASE,c)
    return old.local(base,c)


def source(base,c):
    return old.source(old.BASE,c)


def code(names):
    return {n:digest(ROOT/"tools"/(n+".py")) for n in names}


def design(base,arena):
    original=old.verify(old.BASE,arena)
    previous=old.audit_of(old.BASE)
    supplement=old.audit_of(order.BASE)
    require(original["seeds"]==list(SEEDS) and original["jobs"]==320 and
            original["stage"]=="test" and supplement["runs"]==8,"Wrong source")
    plan={k:original[k] for k in ("task37_sha256","matrix37_sha256","versions","oracle","official",
                                  "seeds","inputs","jobs")}
    plan.update(stage="ablation",policies=list(A),cells=len(A)*len(SEEDS),controls={},
                modules=original["modules"]|code(("task4_3_order_only","task4_4_matrix","task4_4_run")),
                protocol_sha256=digest(ROOT/"docs/task4_4_protocol.md"),
                references={n:digest(p/"audit.json") for n,p in (("main",old.BASE),("orders",order.BASE))})
    for c in cells(plan):
        if c.policy not in REUSED:
            continue
        path=folder(base,c)
        pins=(supplement if c.policy=="order_only" else previous)["files"][path.name]
        require(set(old.FILES)<=pins.keys() and all(digest(path/k)==v for k,v in pins.items()),
                "Control changed "+path.name)
        plan["controls"][path.name]=pins
    return plan


def extra(base):
    return dict(freeze_sha256=digest(base/"freeze.json"),policies=list(B),cells=len(B)*len(SEEDS),
                modules=code(("task4_4_host","task4_4_gpu")))


def verify(base=BASE,arena=ARENA):
    plan=read_json(base/"freeze.json")
    other=read_json(base/"addendum.json")
    require(plan==design(base,arena) and other==extra(base),"Task 4.4 input or code drift")
    plan["policies"]+=other["policies"]
    plan["cells"]+=other["cells"]
    plan["modules"].update(other["modules"])
    return plan


def freeze(base,arena):
    require(not any((base/f).exists() for f in ("freeze.json","runs","addendum.json")), "Use a fresh directory")
    plan=design(base,arena)
    base.mkdir(exist_ok=True,parents=True)
    (base/".gitignore").write_bytes(b"/runs/\n/ledger_cache/\n/logs/\n")
    write_json(base/"freeze.json",plan)
    write_json(base/"addendum.json",extra(base))
    print("Pinned 24 existing and 88 new replays",flush=True)
