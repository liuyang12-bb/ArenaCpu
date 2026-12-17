"""Arena-Tune replay. S0 GPU decisions, FIFO within each level and TUNE after placement."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task3_3_audit import CATALOG, ORACLE
from task4_5_run import environment
from task4_7_matrix import code
from task4_9_model import CLOCKS, TABLE
import task4_15_policy as engine

DATA = ROOT/"results"
BASE = DATA/"task4_22"
PROTOCOL = BASE/"arena_protocol.json"
ARM = "Arena-Tune"
SOURCES = {"w90-quad-125": DATA/"task4_13/confirm/w90-quad-125",
           "w60-normal-250": DATA/"task4_13/confirm/w60-normal-250",
           "w90-quad-250": DATA/"task4_21c/inputs/w90-quad-250",
           "raw250": DATA/"task4_20/inputs/raw250", "norm250": DATA/"task4_20/inputs/norm250"}
ORDER = (("w90-quad-125","D"),("w90-quad-125","B"),("w90-quad-250","B"),
         ("w60-normal-250","B"),("raw250","B"),("norm250","B"))


def name(cell):
    return "_".join(map(str,cell))


def design():
    modules = set(("task4_15_fast","task4_15_policy","task4_22_arena","task4_22_tune",
                   "task3_9_slots","task4_13_verify","task4_11_verify","task4_9_audit"))
    sources = {}
    cells = []
    for sc,g in ORDER:
        src = SOURCES[sc]
        f = read_json(src/"freeze.json")
        start = 58001 if sc in ("raw250","norm250") else 53101
        seeds = list(range(start,start+8))
        require(f["seeds"]==seeds and f["scene"]==sc and f["route"]=="ends" and
                f["beta"]==(.125 if sc=="w90-quad-125" else .25) and f["periods"]["balanced"]==12
                and f["oracle"]["gpu_rates_sha256"]==digest(ORACLE/"gpu_rates.json")
                and f["oracle"]["catalog_sha256"]==digest(CATALOG) and f["strict_sha256"]==digest(TABLE)
                and f["trials_sha256"]==digest(CLOCKS) and code(f["modules"])==f["modules"],
                "Input or module drift "+sc)
        modules.update(f["modules"])
        anchors = {}
        for seed in seeds:
            folder = src/"holdout/inputs"/f"m30_l3_s{seed}"
            levels = src/"holdout/levels"/f"balanced_s{seed}.json"
            meta = f["inputs"][folder.name]
            require(meta==read_json(folder/"meta.json") and meta["jobs"]==320
                    and f["levels"][levels.name]==digest(levels)
                    and all(meta[k+"_sha256"]==digest(folder/filename) for k,filename in
                            (("trace","simulate_trace_philly.csv"),("topology","sim_cluster_spec.json"),
                             ("labels","labels.json"))),"Changed payload")
            anchors[str(seed)] = dict(meta=digest(folder/"meta.json"),levels=digest(levels),
                                       **{k:meta[k+"_sha256"] for k in ("trace","topology","labels")})
            cells.append([sc,g,seed,ARM])
        sources[sc] = dict(source=src.relative_to(ROOT).as_posix(),freeze=digest(src/"freeze.json"),
                           beta=f["beta"],inputs=anchors,official=f["official"],oracle=f["oracle"])
    return dict(stage="task4_22",arm=ARM,cells=cells,code=code(sorted(modules)),sources=sources,
                jobs=320,group_rule="B native fallback, D direct only",queue="balanced/fifo",
                gpu_policy="Arena Crius S0",ap_policy="GPU first",host_policy="TUNE at commit",
                clock="300s, new physical GPU slot only",cpu=6,cache_gb=62.5,route="ends")


def replay(cell, stamp):
    from task4_22_tune import tune_assign
    scene,group,seed,arm = cell
    src = SOURCES[scene]
    spec = read_json(src/"freeze.json")
    meta = spec["inputs"][f"m30_l3_s{seed}"]
    require(arm==ARM and group in ("B","D"),"Cell mismatch")
    calls = []

    def assign(service, shapes, commit):
        require(commit and service.aware and not service.optimize and not service.predict_host,
                "Unexpected placement preview, quota or AP control")
        calls.append(service.e.round)
        return tune_assign(service,shapes,commit)

    def save(path,r):
        if path.name=="run.json":
            require(r["arm"]==arm and r["switches"]=="C" and not r["improved_gpu"]
                    and not r["host_aware"] and not r["ap_selected"] and r["queue_mode"]=="fifo"
                    and calls==list(range(len(calls))) and bool(calls),"Wrong GPU path or TUNE calls")
            r.update(stage="task4_22",gpu_policy="S0",host_policy="TUNE",active_cache=True,
                     move_ram=True,tune_commits=len(calls),nominal_cpu=6,spread=0,
                     sensitive_pct=100*(1-meta["templates"]["low_sensitivity"]/meta["jobs"]))
        write_json(path,r)

    # C alone routes the active quota flag while keeping Native, GPU-only selection,
    # FIFO, physical-slot migration accounting and the unmodified snapshot clock.
    with (patch.dict(engine.SWITCHES,{ARM:"C"}),patch.object(engine.policy.Service,"assign",assign),
          patch.object(engine,"write_json",save)):
        engine.run(src,BASE,cell,stamp)


def receipt(cell,stamp):
    d = BASE/"runs"/name(cell)
    done = read_json(d/"complete.json")
    m = read_json(d/"run.json")
    stats = read_json(d/"metrics.json")
    require([m[k] for k in ("scene","group","seed","arm")]==cell
            and m["stage"]=="task4_22" and m["protocol_sha256"]==done["protocol_sha256"]==stamp
            and m["freeze_sha256"]==done["freeze_sha256"]==digest(SOURCES[cell[0]]/"freeze.json")
            and m["gpu_policy"]=="S0" and m["host_policy"]=="TUNE"
            and not m["improved_gpu"] and not m["ap_selected"] and not m["host_aware"]
            and not m["ap_forecast"] and m["active_cpu"] and m["active_cache"] and m["move_ram"]
            and m["queue_mode"]=="fifo" and m["direct_only"]==(cell[1]=="D")
            and m["tune_commits"]==stats["rounds"] and stats["stop_reason"]=="drained"
            and stats["submitted"]==stats["completed"]==320
            and {"run.json","jobs.json","queues.json","slots.jsonl.gz","rounds.jsonl.gz","metrics.json"}
                <=done["files"].keys() and all(digest(d/k)==v for k,v in done["files"].items()),
            "Run mismatch "+d.name)
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=int)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    if args.index is not None:
        plan = read_json(PROTOCOL)
        cell = plan["cells"][args.index]
        require(plan["code"]==code(plan["code"]) and digest(SOURCES[cell[0]]/"freeze.json")==
                plan["sources"][cell[0]]["freeze"],"Frozen source drift")
        return replay(cell,digest(PROTOCOL))
    plan = design()
    if not PROTOCOL.exists():
        require(not args.verify,"Missing Arena protocol")
        BASE.mkdir(parents=True,exist_ok=True)
        write_json(PROTOCOL,plan)
    require(read_json(PROTOCOL)==plan and 0<args.workers<=7,"Changed protocol or invalid concurrency")
    for sub in ("runs","logs"):
        (BASE/sub).mkdir(exist_ok=True)
    stamp=digest(PROTOCOL)

    def one(i):
        cell=plan["cells"][i]
        path=BASE/"runs"/name(cell)
        if not path.exists():
            require(not args.verify,"Missing "+path.name)
            log=BASE/"logs"/(path.name+".log")
            with log.open("ab") as f:
                rc=subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                                   "--index",str(i)],env=environment(),stdout=f,stderr=subprocess.STDOUT)
            if rc.returncode:
                raise RuntimeError(path.name+log.read_bytes()[-2400:].decode(errors="replace"))
        m=receipt(cell,stamp)
        return path.name,m["wall_seconds"],m["tune_commits"]

    print(ARM,stamp,flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(one,i) for i in range(len(plan["cells"][:args.limit]))]
        for i,t in enumerate(as_completed(pending),1):
            if t.exception():
                for task in pending:
                    task.cancel()
            print(i,*t.result(),flush=True)
    require(design()==plan,"Protocol drift")


if __name__=="__main__":
    main()
