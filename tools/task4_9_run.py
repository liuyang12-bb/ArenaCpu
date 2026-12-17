"""Task 4.9 paired Arena replays. One pristine interpreter per policy and window."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_3_audit import ORACLE
from task4_5_queue import Launch
from task4_5_run import environment
import task4_6_fast as fast
from task4_6_model import selection
import task4_7_matrix as m
import task4_7_policy as arms
from task4_9_model import TABLE, CLOCKS, calibration
import task4_9_policy as policy

BASE = ROOT/"results/task4_9"
SOURCE = ROOT/"results/task4_8/background"
MODULES = ("task4_8c_model","task4_8d_catalog","task4_8d_transfer","task4_8d_analysis",
           "task4_9_model","task4_9_policy","task4_9_run")


def cells():
    for panel,group,policies in (("mixed","B",("Joint","S4","S0")),
                                  ("mixed","D",("Joint","S4","S0")),
                                  ("limited","B",("Joint","S4","S0","AP","Fixed"))):
        for seed in m.HOLDOUT_SEEDS:
            for arm in policies:
                yield panel, group, seed, arm


def name(cell):
    return "_".join(map(str,cell))


def freeze():
    origin = read_json(SOURCE/"freeze.json")
    require(m.code(origin["modules"])==origin["modules"] and
            origin["oracle"]["gpu_rates_sha256"]==digest(ORACLE/"gpu_rates.json"),"Changed parent")
    return dict(parent_sha256=digest(SOURCE/"freeze.json"),modules=m.code(MODULES),
                strict_sha256=digest(TABLE),trials_sha256=digest(CLOCKS),
                dp_service={k:list(v) for k,v in calibration().items()},scenario="balanced",
                arms=[list(c) for c in cells()], jobs=320)


def one(base,cell):
    import task3_7_run as runner
    import task3_9_trace as recorder
    import task2_9_simulate as execution
    import task4_0_policy as fit
    import task4_2_exchange as exchange
    panel,group,seed,arm = cell
    c = m.Cell("holdout",group,"balanced",seed,"S0" if arm=="S0" else "S4")
    plan = read_json(SOURCE/"freeze.json")
    src,labels = m.source(SOURCE,c),m.level_path(SOURCE,c)
    require(plan["levels"][labels.name]==digest(labels) and read_json(base/"freeze.json")==freeze(),
            "Inputs drifted")
    target = base/"runs"/name(cell)
    require(not target.exists(),"Already exists")
    out = Path(mkdtemp(dir=base/"logs",prefix=target.name+"_"))
    flags = m.settings(c.policy)
    nodes = topology(src/m.hold.SPEC)
    rates = selection(group,read_json(ORACLE/"gpu_rates.json"))
    period = plan["periods"][c.scenario]
    initial = m.levels(SOURCE,c)
    observe = recorder.observe
    controllers = []
    def assemble(engine,stream):
        fast.install(engine)
        service = engine.ap_service = policy.Service(engine,rates,panel,arm)
        if service.aware:
            algorithm = policy.Joint(engine,nodes,rates,out)
        else:
            algorithm = arms.build(c,engine,nodes,rates,out)
            if arm!="S0":
                service.legacy = algorithm.host
        controller = Launch(engine,initial,period,flags["queue_mode"],algorithm)
        controller.install()
        observe(engine,stream)
        algorithm.install()
        controllers.append((controller,service))

    legacy = m.hold.Cell(30,3,6,False,seed,"share")
    with ExitStack() as stack:
        history = stack.enter_context(arms.install(c,nodes,rates))
        for obj,method,replacement in ((runner.matrix,"folder",lambda *_:out),
              (runner.matrix,"inputs",lambda *_:src),(recorder,"observe",assemble),
              (execution.Execution,"snapshot",policy.snapshot)):
            stack.enter_context(patch.object(obj,method,replacement))
        if arm in ("Fixed","Joint"):
            stack.enter_context(patch.object(fit,"preview",policy.preview))
            stack.enter_context(patch.object(exchange,"layout",policy.layout))
        stack.enter_context(recorder.capture(out))
        runner.replay(SOURCE,m.ARENA,legacy,digest(SOURCE/"freeze.json"))
    (ctrl,service), = controllers
    info = read_json(out/"run.json")
    if arm!="S0":
        write_json(out/"bridge.json",ctrl.policy.close())
        info.update(policy="balance",execution_policy="active",move_ram=False,
                    bridge_sha256=digest(out/"bridge.json"),targets_sha256=digest(out/"targets.jsonl.gz"))
    write_json(out/"queues.json",ctrl.events)
    require(history["direct"]>0 and (group=="B" or history["fallback"]==0),"Lookup policy broken")
    info.update(panel=panel,group=group,stage="task4_9",arm=arm,variant=arm,supply=1.0,
                direct_only=group=="D",host_response="min_relative_and_loader",extra_indexes=True,
                mq_scenario=c.scenario,mq_period=period,uncached_db_queries=dict(history),
                levels_sha256=digest(labels),queues_sha256=digest(out/"queues.json"),
                slots_sha256=digest(out/"slots.jsonl.gz"),ap_stats=dict(service.stats),
                ap_selected=service.optimize,ap_forecast=service.aware,**flags)
    write_json(out/"run.json",info)
    write_json(out/"complete.json",dict(files={p.name:digest(p) for p in out.iterdir() if p.is_file()},
                                      freeze_sha256=digest(base/"freeze.json")))
    out.rename(target)


def run(base,cell):
    out = base/"runs"/name(cell)
    if out.exists():
        record = read_json(out/"complete.json")
        require(record["freeze_sha256"]==digest(base/"freeze.json") and
                all(digest(out/k)==v for k,v in record["files"].items()),"Stale output")
        return
    log = base/"logs"/(name(cell)+".log")
    cmd = [sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"--base",str(base),
           "--index",str(list(cells()).index(cell))]
    with log.open("ab") as f:
        result = subprocess.run(cmd,env=environment(),stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_bytes()[-2200:].decode(errors="replace"),flush=True)
        raise RuntimeError(name(cell))
    print(name(cell),read_json(out/"run.json")["wall_seconds"],"s",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--index",type=int)
    p.add_argument("--limit",type=int)
    args = p.parse_args()
    base = args.base.resolve()
    if args.index is not None:
        return one(base,list(cells())[args.index])
    for d in ("logs","runs"):
        (base/d).mkdir(parents=True,exist_ok=True)
    if not (base/"freeze.json").exists():
        (base/".gitignore").write_bytes(b"/runs/\n/logs/\n")
        write_json(base/"freeze.json",freeze())
    require(read_json(base/"freeze.json")==freeze(),"New base required")
    print("Matrix",len(list(cells())),digest(base/"freeze.json"),flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(partial(run,base),list(cells())[:args.limit]))


if __name__ == "__main__":
    main()
