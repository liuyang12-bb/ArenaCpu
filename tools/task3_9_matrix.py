"""Task 3.9, pair independent and repeat windows separately, preserving native input contracts."""
import argparse
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
import task3_9_holdout as hold
from task3_8_matrix import Cell, legacy, ARENA

BASE = ROOT / "results/task3_9"
MIXES, SEEDS = hold.MIXES, hold.SEEDS
POLICIES = ("share", "native", "target", "free")
PROTOCOL = ROOT/"docs/task3_9_protocol.md"


def cells(seeds):
    return tuple(Cell(m, 3, 6, s, p) for s in seeds for m in MIXES for p in POLICIES)


CELLS = cells(SEEDS)


def folder(base,cell):
    if cell.policy == "share":
        return hold.folder(base/"holdout",legacy(cell))
    return base/"runs"/f"m{cell.mix}_l{cell.load}_c{cell.cpu}_s{cell.seed}_{cell.policy}"


def source(base,cell):
    return hold.inputs(base/"holdout",legacy(cell))


def build(base, arena):
    archive = base/"holdout"
    seeds = tuple(read_json(archive/"freeze.json")["seeds"])
    if seeds==SEEDS:
        control = hold
    else:
        import task3_9_repeat_controls as control
        require(seeds==tuple(range(3801,3809)), "Unknown source")
    control.verify(archive,arena)
    parent = read_json(archive/"freeze.json")
    pinned = read_json(ROOT/"results/task3_8/holdout/probes/freeze.json")
    names = ("task3_8_plan","task3_8_run","task3_8_validation","task3_2_allocate","task2_9_simulate")
    modules={k:digest(ROOT/"tools"/(k+".py")) for k in
             (*names,"task3_9_matrix","task3_9_trace","task3_9_run","task3_9_policy","task3_7_run")}
    require(all(modules[k]==pinned["modules"][k] for k in names), "Old policy drift")
    return dict(primary=dict(mix=90,load=3,cpu=6,policy="native",control="share",strict_goal_pct=20),
                seeds=list(seeds),policies=list(POLICIES),cells=len(cells(seeds)),mixes=list(MIXES),
                protocol_sha256=digest(PROTOCOL),modules=modules,oracle=parent["oracle"],
                controls_sha256=digest(archive/"freeze.json"),inputs=parent["inputs"],
                task37_sha256=parent["task37_sha256"],matrix37_sha256=parent["matrix37_sha256"],
                versions=parent["versions"],original_stage_sha256=digest(ROOT/"results/task3_8/holdout/probes/freeze.json"),
                official={p:digest(arena/p) for p in ("scheduler.py","macro/macro_def.py","simulator.py")})


def verify(base=BASE,arena=ARENA):
    saved=read_json(base/"freeze.json")
    require(saved==build(base,arena),"Inputs, protocol or scheduler changed")
    return saved


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--arena",type=Path,default=ARENA)
    a=p.parse_args()
    base=a.base.resolve()
    if not a.verify:
        require(not (base/"freeze.json").exists() and not (base/"runs").exists(),"Expected a fresh group")
        write_json(base/"freeze.json",build(base,a.arena.resolve()))
    plan=verify(base,a.arena.resolve())
    print(plan["cells"], "cells", digest(base/"freeze.json"))
