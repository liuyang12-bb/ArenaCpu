"""Run the frozen Task 4.7 ablation and paired holdout, in fresh interpreters."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_3_audit import ORACLE
from task4_5_queue import Launch
from task4_5_run import environment
import task4_6_fast as fast
from task4_6_model import selection
import task4_7_matrix as m
import task4_7_policy as arms


def one(base,arena,c,sha):
    import task3_7_run as runner
    import task3_9_trace as recorder
    plan=read_json(base/"freeze.json")
    src,labels=m.source(base,c),m.level_path(base,c)
    require(c in m.cells() and not m.reused(c) and digest(base/"freeze.json")==sha and
            plan["levels"][labels.name]==digest(labels) and m.code(plan["modules"])==plan["modules"] and
            plan["oracle"]["gpu_rates_sha256"]==digest(ORACLE/"gpu_rates.json"), "Changed inputs or invalid run")
    target=m.folder(base,c)
    require(not target.exists(), "Do not overwrite an existing replay")
    out=Path(mkdtemp(dir=base/"logs",prefix=target.name+"_"))
    flags=m.settings(c.policy)
    joint=c.policy not in ("S0","S1")
    nodes=topology(src/m.hold.SPEC)
    rates=selection(c.group,read_json(ORACLE/"gpu_rates.json"))
    period=plan["periods"][c.scenario]
    initial=m.levels(base,c)
    observe=recorder.observe
    controllers=[]
    def assemble(engine,stream):
        fast.install(engine)
        policy=arms.build(c,engine,nodes,rates,out)
        controller=Launch(engine,initial,period,flags["queue_mode"],policy)
        controller.install()
        observe(engine,stream)
        policy.install()
        controllers.append(controller)

    legacy=m.hold.Cell(30,3,6,False,c.seed,"share")
    with arms.install(c,nodes,rates) as history, patch.object(runner.matrix,"folder",lambda *_:out), \
            patch.object(runner.matrix,"inputs",lambda *_:src), patch.object(recorder,"observe",assemble), \
            recorder.capture(out):
        runner.replay(base,arena,legacy,sha)
    control,=controllers
    info=read_json(out/"run.json")
    if joint:
        write_json(out/"bridge.json",control.policy.close())
        info.update(policy="balance",execution_policy="active",move_ram=True,
                    bridge_sha256=digest(out/"bridge.json"),targets_sha256=digest(out/"targets.jsonl.gz"))
    write_json(out/"queues.json",control.events)
    require(history["direct"]>0 and (c.group=="B" or history["fallback"]==0), "Bad evidence")
    info.update(group=c.group, stage=c.stage, arm=c.policy, variant=c.policy, supply=1.0,
                direct_only=c.group=="D", host_response="actual_gpu_fraction", extra_indexes=True,
                mq_scenario=c.scenario, mq_period=period, uncached_db_queries=dict(history),
                levels_sha256=digest(labels), queues_sha256=digest(out/"queues.json"),
                slots_sha256=digest(out/"slots.jsonl.gz"), **flags)
    require((out/"slots.jsonl.gz").stat().st_size>0 and control.events,"Missing ledgers")
    write_json(out/"run.json",info)
    write_json(out/"complete.json",dict(run_sha256=digest(out/"run.json"),freeze_sha256=sha))
    out.rename(target)


def run(base,arena,workers,resume,limit,stage):
    plan=m.verify(base,arena)
    sha=digest(base/"freeze.json")
    work=[c for c in m.cells() if not m.reused(c) and (not stage or c.stage==stage)][:limit]
    todo=[]
    for c in work:
        path=m.folder(base,c)
        if path.exists():
            require(resume and read_json(path/"complete.json")==dict(
                run_sha256=digest(path/"run.json"),freeze_sha256=sha), "Stale or existing "+path.name)
        else:
            todo.append(c)
    for k in ("logs","runs"):
        (base/k).mkdir(exist_ok=True)
    print("Frozen",sha,"pending",len(todo),"workers",workers,flush=True)

    def worker(c):
        out=m.folder(base,c)
        args=[sys.executable,"-B",str(Path(__file__).resolve()),"one","--base",str(base),
              "--arena",str(arena),"--index",str(m.cells().index(c)),"--sha",sha]
        log=base/"logs"/(out.name+".log")
        with log.open("ab") as f:
            ret=subprocess.run(args,env=environment(),stdout=f,stderr=subprocess.STDOUT)
        if ret.returncode:
            print(out.name,log.read_bytes()[-1600:].decode(errors="replace"),flush=True)
            raise RuntimeError("Replay failed "+out.name)
        print("OK",out.name,read_json(out/"run.json")["wall_seconds"],flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,c) for c in todo]
        try:
            for f in futures:
                f.result()
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    require(m.verify(base,arena)==plan, "Experiment changed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("start","freeze","run","verify","one"))
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--stage",choices=("ablation","holdout"))
    p.add_argument("--workers",type=int,default=8,choices=range(1,17))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--limit",type=int,default=240,choices=range(1,241))
    p.add_argument("--index",type=int)
    p.add_argument("--sha")
    a=p.parse_args()
    base,arena=a.base.resolve(),a.arena.resolve()
    if a.action in ("start","freeze"):
        m.prepare(base,arena)
    if a.action in ("start","run"):
        run(base,arena,a.workers,a.resume,a.limit,a.stage)
    if a.action=="one":
        one(base,arena,m.cells()[a.index],a.sha)
    if a.action=="verify":
        print("Verified cells",m.verify(base,arena)["cells"])
