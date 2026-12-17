"""Reproducible 4.10 cluster experiment. One isolated Arena interpreter per cell."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch
import argparse
import subprocess
import sys

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task4_5_run import environment
import task4_7_matrix as m
import task4_9_run as old
import task4_10_workload as work
from task4_10_policy import Service, POOLS, ARMS

BASE = ROOT/"results/task4_10"
MODULES = (*old.MODULES,"task4_10_policy","task4_10_run","task4_10_workload")
BASIC = ("S0","S4","Joint")
DESIGN = (("datamix","half","B",ARMS), ("vision","half","B",ARMS),
          ("datamix","quarter","B",ARMS), ("datamix","one","B",BASIC),
          ("datamix","half","D",BASIC))


def cells():
    for panel,pool,group,arms in DESIGN:
        for seed in work.PANELS[panel]:
            for arm in arms:
                yield panel,pool,group,seed,arm


def name(cell):
    return "_".join(map(str,cell))


def freeze(base,create=False):
    plan = work.prepare(base,create)
    require(m.code(plan["modules"])==plan["modules"],"Changed parent modules")
    plan["modules"].update(m.code(MODULES))
    plan.update(stage="task4_10",arms=[list(c) for c in cells()],pools=POOLS,
                parent_49=digest(old.BASE/"freeze.json"),strict_sha256=digest(old.TABLE),
                trials_sha256=digest(old.CLOCKS),dp_service={k:list(v) for k,v in old.calibration().items()},
                comparison="Joint vs S4 in datamix/half/B, paired mean JCT",
                windows_per_panel=8,scenario="balanced",opaque_input="one balanced pass")
    return plan


def one(base,cell,stamp):
    import task4_0_policy as fit
    import task4_2_exchange as exchange
    panel,pool,group,seed,arm = cell
    plan = read_json(base/"freeze.json")
    require(stamp==digest(base/"freeze.json") and plan["modules"]==m.code(plan["modules"])
            and digest(old.TABLE)==plan["strict_sha256"] and digest(old.CLOCKS)==plan["trials_sha256"]
            and plan["oracle"]["gpu_rates_sha256"]==digest(old.ORACLE/"gpu_rates.json")
            and work.panel(seed)==panel and list(cell) in plan["arms"],"Changed replay design")
    info = plan["inputs"][f"m30_l3_s{seed}"]
    sensitive = 100*(1-info["templates"]["low_sensitivity"]/info["jobs"])
    def save(path,record):
        if path.name=="run.json":
            record.update(panel=panel,pool=pool,stage="task4_10",sensitive_pct=sensitive,
                          loader_per_gpu=POOLS[pool],loader_ratio=POOLS[pool]/6,
                          active_cpu=arm not in ("Shared","S0"),
                          workload=panel,host_response="min_relative_and_budgeted_input")
        write_json(path,record)
    # 4.9's entry point already runs the pinned native scheduler, LP, migration
    # and slot recorder. Redirect only this interpreter's frozen source, service
    # and metadata. Shared must also use joint previews and exchange comparisons.
    with ExitStack() as stack:
        for mod,field,value in ((old,"SOURCE",base),(old,"name",lambda _:name(cell)),
                                (old,"freeze",lambda:plan),(old,"write_json",save),
                                (old.policy,"Service",Service)):
            stack.enter_context(patch.object(mod,field,value))
        if arm=="Shared":
            stack.enter_context(patch.object(fit,"preview",old.policy.preview))
            stack.enter_context(patch.object(exchange,"layout",old.policy.layout))
        old.one(base,(pool,group,seed,arm))


def run(base,stamp,cell):
    path = base/"runs"/name(cell)
    if path.exists():
        prior = read_json(path/"complete.json")
        require(stamp==prior["freeze_sha256"] and all(digest(path/k)==v for k,v in prior["files"].items()),
                "Stale replay")
        return
    log = base/"logs"/(name(cell)+".log")
    cmd = [sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"--base",str(base),
           "--stamp",stamp,"--index",str(list(cells()).index(cell))]
    with log.open("ab") as f:
        code = subprocess.run(cmd,env=environment(),stdout=f,stderr=subprocess.STDOUT).returncode
    if code:
        print(log.read_bytes()[-2200:].decode(errors="replace"),flush=True)
        raise RuntimeError(name(cell))
    print(path.name,read_json(path/"run.json")["wall_seconds"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--limit",type=int)
    p.add_argument("--index",type=int)
    p.add_argument("--stamp")
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    base = args.base.resolve()
    if args.index is not None:
        return one(base,list(cells())[args.index],args.stamp)
    path = base/"freeze.json"
    if not path.exists():
        require(not args.verify,"Missing design")
        base.mkdir(parents=True,exist_ok=True)
        for d in ("logs","runs"):
            (base/d).mkdir(exist_ok=True)
        (base/".gitignore").write_bytes(b"/runs/\n/logs/\n")
        write_json(path,freeze(base,True))
    require(read_json(path)==freeze(base),"Changed inputs or scheduler")
    stamp = digest(path)
    print("verified design",stamp,len(list(cells())),"replays",flush=True)
    if not args.verify:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(partial(run,base,stamp),list(cells())[:args.limit]))


if __name__=="__main__":
    main()
