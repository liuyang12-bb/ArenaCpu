"""One isolated, single-threaded worker per 4.4 replay. Never rewrite old experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

if __name__ == "__main__" and sys.argv[1:2] == ["one"] and "--base" in sys.argv:
    # Check the worker before importing the simulator or creating any output.
    import hashlib
    import json
    lock = Path(sys.argv[sys.argv.index("--base")+1])/"freeze.json"
    if json.loads(lock.read_text(encoding="utf8"))["modules"]["task4_4_run"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise SystemExit("Refused stale worker before replay")

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_9_slots import RESTART
from task4_2_policy import Adaptive
from task4_2_priority import adapter
from task4_3_order_only import Native
import task4_4_matrix as m


def hooks(engine,arm,nodes,rates,out):
    resource,arrival,restart=m.flags(arm)
    s=engine.scheduler
    original_sort=s._sort_jobs
    original_retry=getattr(s,RESTART)
    obj=adapter(Adaptive if resource else Native)(engine,"priority",nodes,rates,out)
    obj.install()
    if not restart:
        setattr(s,RESTART,original_retry)
    obj.arrivals=[]

    def trace(jobs):
        before=list(original_sort(jobs))
        after=sorted(before,key=obj.priority) if arrival else before
        obj.arrivals.append(dict(round=engine.round,before=[j.alias for j in before],
                                 after=[j.alias for j in after]))
        if resource:
            obj.stats["arrival_batches"]+=1
            obj.stats["reordered_batches"]+=int(any(a is not b for a,b in zip(before,after)))
        return after
    s._sort_jobs=trace
    return obj


def one(base,arena,c,sha,extra):
    import task3_7_run as runner
    import task3_9_trace as recorder
    import task4_4_host as host
    import task4_4_gpu as gpu
    from task3_3_audit import ORACLE
    require(sha==digest(base/"freeze.json") and extra==digest(base/"addendum.json"),"Manifest drift")
    plan=read_json(base/"freeze.json")
    modules=plan["modules"]|read_json(base/"addendum.json")["modules"]
    require(m.code(modules)==modules and c.policy not in m.REUSED,"Bad arm or edited code")
    out,src=m.folder(base,c),m.source(base,c)
    require(not out.exists(),"Output already exists")
    nodes=topology(src/m.hold.SPEC)
    rates=read_json(ORACLE/"gpu_rates.json")
    objects=[]
    def init(engine):
        objects.append(hooks(engine,c.policy,nodes,rates,out))
    resource,arrival,restart=m.flags(c.policy)
    legacy=m.old.legacy(c)._replace(policy="share")
    with ExitStack() as stack:
        if c.policy in m.B:
            stack.enter_context((host if c.policy in m.HOST else gpu).install(c.policy))
        stack.enter_context(patch.object(runner.matrix,"folder",lambda *_:out))
        stack.enter_context(patch.object(runner.matrix,"inputs",lambda *_:src))
        # capture owns the slot stream. Close and finalize gzip before hashing it.
        with recorder.capture(out,init):
            runner.replay(base,arena,legacy,sha)
        obj,=objects
        data=read_json(out/"run.json")
        if resource:
            write_json(out/"bridge.json",obj.close())
            data.update(policy="priority",execution_policy="active",move_ram=True,
                        bridge_sha256=digest(out/"bridge.json"),targets_sha256=digest(out/"targets.jsonl.gz"))
        else:
            write_json(out/"orders.json",dict(orders=obj.orders,stats=dict(obj.stats)))
            data.update(orders_sha256=digest(out/"orders.json"))
        write_json(out/"arrivals.json",obj.arrivals)
        data.update(variant=c.policy,arrivals_sha256=digest(out/"arrivals.json"),
                    slots_sha256=digest(out/"slots.jsonl.gz"),
                    switches=dict(resource=resource,arrival=arrival,restart=restart,
                                  active_cpu=resource and c.policy not in ("no_host","no_cpu"),
                                  active_cache=resource and c.policy not in ("no_host","no_cache")))
        if c.policy in m.B:
            data.update(ablation_sha256=extra)
        require((out/"slots.jsonl.gz").stat().st_size>0,"Missing completed slot ledger")
        write_json(out/"run.json",data)
        write_json(out/"complete.json",dict(run_sha256=digest(out/"run.json"),freeze_sha256=sha))


def run(base,arena,workers,resume,stage):
    plan=m.verify(base,arena)
    sha,extra=(digest(base/k) for k in ("freeze.json","addendum.json"))
    order=("resource","both","resource_arrival","resource_restart","arrival",*m.B)
    selected=[arm for arm in order if stage=="all" or (arm in m.A)==(stage=="A")]
    todo=[]
    for arm in selected:
        for c in m.cells(plan):
            if c.policy!=arm:
                continue
            out=m.folder(base,c)
            if out.exists():
                require(resume and (out/"complete.json").is_file() and read_json(out/"complete.json")==
                        dict(run_sha256=digest(out/"run.json"),freeze_sha256=sha),"Existing or incomplete "+out.name)
            else:
                todo.append(c)
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")
    (base/"logs").mkdir(exist_ok=True)
    print("Starting",len(todo),"replays with",workers,"workers",flush=True)
    def worker(c):
        out=m.folder(base,c)
        args=[sys.executable,"-B",str(Path(__file__).resolve()),"one","--base",str(base),
              "--arena",str(arena),"--arm",c.policy,"--seed",str(c.seed),"--sha",sha,"--extra",extra]
        log=base/"logs"/(out.name+".log")
        with log.open("ab") as f:
            result=subprocess.run(args,env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            print("FAILED",out.name,log.read_bytes()[-1250:].decode(errors="replace"),flush=True)
        else:
            print("OK",out.name,read_json(out/"run.json")["wall_seconds"],flush=True)
        return result.returncode
    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes=list(pool.map(worker,todo))
    require(not any(codes) and plan==m.verify(base,arena),"Replay failed or modified inputs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","run","start","one","verify"))
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--stage",choices=("A","B","all"),default="all")
    p.add_argument("--workers",type=int,default=6,choices=range(1,17))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--seed",type=int,choices=m.SEEDS)
    p.add_argument("--arm",choices=m.A+m.B)
    p.add_argument("--sha")
    p.add_argument("--extra")
    a=p.parse_args()
    base,arena=a.base.resolve(),a.arena.resolve()
    if a.command in ("start","freeze"):
        m.freeze(base,arena)
    if a.command in ("start","run"):
        run(base,arena,a.workers,a.resume,a.stage)
    elif a.command=="one":
        one(base,arena,m.Cell(30,3,6,a.seed,a.arm),a.sha,a.extra)
    elif a.command=="verify":
        print(m.verify(base,arena)["cells"])
