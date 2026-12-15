"""Replay the paired six policies with a common multi-queue adapter."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest,read_json,write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_3_audit import ORACLE
from task4_2_policy import Adaptive
from task4_3_order_only import Native
from task4_5_queue import Launch
import task4_5_matrix as m


def one(base,arena,c,sha):
    import task3_7_run as runner
    import task3_9_trace as recorder
    plan=read_json(base/"freeze.json")
    out,src=m.folder(base,c),m.source(base,c)
    labels=m.level_path(base,c)
    require(c in m.cells(plan) and not out.exists() and digest(base/"freeze.json")==sha and
            plan["levels"][labels.name]==digest(labels) and m.code(plan["modules"])==plan["modules"],
            "Existing output or stale inputs")
    period=plan["periods"][c.scenario]
    initial=m.levels(base,c)
    nodes=topology(src/m.hold.SPEC)
    rates=read_json(ORACLE/"gpu_rates.json")
    resource,mode=c.policy.split("_")
    joint=resource=="joint"
    controllers=[]
    observe=recorder.observe
    def assemble(engine,stream):
        policy=(Adaptive if joint else Native)(engine,"balance",nodes,rates,out)
        controller=Launch(engine,initial,period,mode,policy)
        controller.install()
        observe(engine,stream)
        policy.install()
        controllers.append(controller)

    legacy=m.hold.Cell(30,3,6,False,c.seed,"share")
    with patch.object(runner.matrix,"folder",lambda *_:out),patch.object(runner.matrix,"inputs",lambda *_:src), \
            patch.object(recorder,"observe",assemble), recorder.capture(out):
        runner.replay(base,arena,legacy,sha)
    control,=controllers
    info=read_json(out/"run.json")
    if joint:
        write_json(out/"bridge.json",control.policy.close())
        info.update(policy="balance",execution_policy="active",move_ram=True,
                    bridge_sha256=digest(out/"bridge.json"),targets_sha256=digest(out/"targets.jsonl.gz"))
    write_json(out/"queues.json",control.events)
    info.update(variant=c.policy,mq_scenario=c.scenario,mq_period=period,
                levels_sha256=digest(labels),queues_sha256=digest(out/"queues.json"),
                slots_sha256=digest(out/"slots.jsonl.gz"))
    require((out/"slots.jsonl.gz").stat().st_size>0 and control.events,"Missing ledgers")
    write_json(out/"run.json",info)
    write_json(out/"complete.json",dict(run_sha256=digest(out/"run.json"),freeze_sha256=sha))


def environment():
    return dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")


def run(base,arena,workers,resume,limit):
    plan=m.verify(base,arena)
    sha=digest(base/"freeze.json")
    todo=[]
    for c in m.cells(plan)[:limit]:
        out=m.folder(base,c)
        if out.exists():
            require(resume and (out/"complete.json").is_file() and read_json(out/"complete.json")==
                    dict(run_sha256=digest(out/"run.json"),freeze_sha256=sha),"Existing or partial "+out.name)
        else:
            todo.append(c)
    (base/"logs").mkdir(exist_ok=True)
    print("Frozen",sha,"pending",len(todo),"workers",workers,flush=True)
    def worker(c):
        out=m.folder(base,c)
        log=base/"logs"/(out.name+".log")
        args=[sys.executable,"-B",str(Path(__file__).resolve()),"one","--base",str(base),
              "--arena",str(arena),"--scenario",c.scenario,"--seed",str(c.seed),
              "--policy",c.policy,"--sha",sha]
        with log.open("ab") as f:
            ret=subprocess.run(args,env=environment(),stdout=f,stderr=subprocess.STDOUT)
        if ret.returncode:
            print(out.name,log.read_bytes()[-1600:].decode(errors="replace"),flush=True)
            raise RuntimeError("Incomplete run "+out.name)
        print("OK",out.name,read_json(out/"run.json")["wall_seconds"],flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0,len(todo),workers*2):
            list(pool.map(worker,todo[i:i+workers*2]))
    require(plan==m.verify(base,arena),"Inputs changed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("start","freeze","run","verify","one"))
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--workers",type=int,default=8,choices=range(1,17))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--limit",type=int,default=240,choices=range(1,241))
    p.add_argument("--seed",type=int,choices=m.SEEDS)
    p.add_argument("--scenario",choices=m.SCENARIOS)
    p.add_argument("--policy",choices=m.POLICIES)
    p.add_argument("--sha")
    a=p.parse_args()
    base,arena=a.base.resolve(),a.arena.resolve()
    if a.action in ("start","freeze"):
        m.freeze(base,arena)
    if a.action in ("start","run"):
        run(base,arena,a.workers,a.resume,a.limit)
    if a.action=="one":
        one(base,arena,m.Cell(a.scenario,a.seed,a.policy),a.sha)
    if a.action=="verify":
        print(m.verify(base,arena)["cells"])
