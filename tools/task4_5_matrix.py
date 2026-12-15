"""Frozen multi-queue workload labels, pinned to the 4.3 main inputs."""
from hashlib import sha256
from typing import NamedTuple
from task2_8_prepare import ROOT,digest,read_json,write_json
from task3_1_audit import require
import task4_4_matrix as old
from task4_4_matrix import hold,ARENA,SEEDS,code

BASE=ROOT/"results/task4_5"
SCENARIOS=("balanced","ordinary","high","fast","slow")
PERIODS=dict(zip(SCENARIOS,(12,12,12,6,24)))
COUNTS=dict(zip(SCENARIOS,((106,108,106),(32,224,64),(128,128,64),(106,108,106),(106,108,106))))
POLICIES=tuple(r+"_"+q for r in ("share","joint") for q in ("fifo","backfill","short"))


class Cell(NamedTuple):
    scenario:str
    seed:int
    policy:str


def cells(plan):
    return tuple(Cell(g,s,p) for g in plan["scenarios"] for s in plan["seeds"] for p in plan["policies"])


def folder(base,c):
    return base/"runs"/f"{c.scenario}_s{c.seed}_{c.policy}"


def source(base,c):
    return old.source(base,old.Cell(30,3,6,c.seed,"share"))


def level_path(base,c):
    return base/"levels"/f"{c.scenario}_s{c.seed}.json"


def levels(base,c):
    return read_json(level_path(base,c))


def generate(scenario,seed):
    ids=[f"job_{n:03d}" for n in range(1,321)]
    ranked=sorted(ids,key=lambda j:sha256(f"arena-mq-45/{seed}/{j}".encode()).digest())
    high,mid,low=COUNTS[scenario]
    require(high+mid+low==len(ids),"Inconsistent level counts")
    labels={j:1+(i>=high)+(i>=high+mid) for i,j in enumerate(ranked)}
    return {j:labels[j] for j in ids}


def design(base,arena):
    parent=old.verify(old.BASE,arena)
    keys=("seeds","task37_sha256","matrix37_sha256","inputs","versions","official","oracle","jobs")
    plan={k:parent[k] for k in keys}
    modules=parent["modules"]|code(("task4_5_matrix","task4_5_queue","task4_5_run"))
    plan.update(stage="mq",modules=modules,protocol_sha256=digest(ROOT/"docs/task4_5_protocol.md"),
                scenarios=list(SCENARIOS),policies=list(POLICIES),periods=PERIODS,
                counts={k:list(v) for k,v in COUNTS.items()},levels={},cells=240,
                parent_sha256=digest(old.BASE/"freeze.json"))
    for g in SCENARIOS:
        for s in SEEDS:
            c=Cell(g,s,"share_fifo")
            path=level_path(base,c)
            require(levels(base,c)==generate(g,s),"Incorrect label inputs")
            plan["levels"][path.name]=digest(path)
    require(len(cells(plan))==plan["cells"] and plan["jobs"]==320,"Unexpected matrix")
    return plan


def freeze(base,arena):
    require(not any((base/k).exists() for k in ("freeze.json","runs","levels")),"Use a fresh directory")
    (base/"levels").mkdir(parents=True)
    (base/".gitignore").write_bytes(b"/runs/\n/logs/\n/ledger_cache/\n")
    for g in SCENARIOS:
        for s in SEEDS:
            write_json(level_path(base,Cell(g,s,"share_fifo")),generate(g,s))
    write_json(base/"freeze.json",design(base,arena))


def verify(base=BASE,arena=ARENA):
    plan=read_json(base/"freeze.json")
    require(plan==design(base,arena),"Workload, labels or frozen scheduler changed")
    return plan
