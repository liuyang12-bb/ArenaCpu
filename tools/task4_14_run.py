"""Replay all Task 4.13 confirmation workloads with additional policies, without editing Arena."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import os
from pathlib import Path
import sys
from tempfile import mkdtemp, TemporaryDirectory
from time import perf_counter

from task2_8_prepare import ROOT, digest, read_json, write_json
from task4_4_verify import require

BASE = ROOT/"results/task4_14"
OLD = ROOT/"results/task4_13"
SEEDS = list(range(53101,53109))
MODULES = ("task4_14_afs","task4_14_allocate","task4_14_sia","task4_14_replay","task4_14_run",
           "task3_9_slots","task4_11_verify","task4_13_verify","task4_4_verify","task4_5_verify")


def protocol():
    import scipy
    from task4_7_matrix import code
    from task4_9_model import CLOCKS,TABLE
    from task4_14_replay import ARMS,CATALOG,ORACLE,PARENT
    audit = read_json(PARENT/"audit.json")
    panel = read_json(OLD/"selection.json")["confirm"]
    require(audit["verified"] and audit["replays"]==96 and audit["protocol"]==digest(OLD/"protocol.json")
            and digest(PARENT/"runs.csv")==audit["uncompressed_sha256"]["runs.csv"],"Parent audit")
    for s in panel:
        path = PARENT/s/"freeze.json"
        f = read_json(path)
        require(audit["freeze"][s]==digest(path) and f["seeds"]==SEEDS and
                code(f["modules"])==f["modules"] and f["oracle"]["catalog_sha256"]==digest(CATALOG) and
                f["oracle"]["gpu_rates_sha256"]==digest(ORACLE/"gpu_rates.json") and
                f["strict_sha256"]==digest(TABLE) and f["trials_sha256"]==digest(CLOCKS),"Parent tables "+s)
    cases = [[s,g] for s in panel for g in panel[s]]
    require(cases==[["w90-quad-125","B"],["w90-quad-125","D"],["w100-quad-125","B"],
                    ["w60-normal-250","B"]],"Changed comparison set")
    return dict(stage="task4_14",cases=cases,primary=cases[0],seeds=SEEDS,jobs=320,arms=list(ARMS),
                archived=["S0","Fixed","Joint"],parent_freezes=audit["freeze"],
                parent_audit=digest(PARENT/"audit.json"),parent_selection=digest(OLD/"selection.json"),
                modules=code(MODULES),python=sys.version.split()[0],scipy=scipy.__version__,
                objective="Pooled all-job mean JCT vs each control. Positive reduction favors Joint.",
                secondary=["P95 JCT","mean total queue","P95 total queue"],
                bootstrap=dict(unit="paired window",draws=5000,seed=3301,confidence=.95),
                service="4.13 ends, host share and GPU-first AP except AFS-Host uses Joint host/plan service",
                policy="Arrival/departure decisions. Baseline-specific queue and GPU scheduling. Compact adapters.",
                timing="300 s, 10/20/40 s by new physical slots, no cost for subset shrink, drain all",
                versions={"FCFS":"FIFO per requested type, fixed width, no migration",
                          "Gavel-TP":"Arena fixed-width sum-throughput MIP, 3 type moves/admission",
                          "Sia-MIP":"normalized fixed-batch goodput MIP, p=0.5, wait=1.1, restart discount",
                          "AFS-L":"short-job order then Eq. 3 per added GPU on discrete heterogeneous profiles",
                          "AFS-Host":"AFS-L with nominal host+AP rates and Joint CPU/AP on commit"})


def name(cell):
    return "_".join(map(str,cell))


def verify(folder,stamp,cell,deep=False):
    d = read_json(folder/"complete.json")
    r = read_json(folder/"run.json")
    require(d["protocol_sha256"]==stamp==r["protocol_sha256"] and
            tuple(r[k] for k in ("scene","group","seed","arm"))==cell and
            set(d["files"])=={"jobs.json","run.json","slots.jsonl.gz","rounds.jsonl.gz"} and
            all(digest(folder/key)==v for key,v in d["files"].items()),"Stale run "+folder.name)
    if deep:
        from task4_14_replay import audit
        require(r["stats"]==audit(folder),"Changed raw audit")
    return r


def one(base,stamp,cell,deep):
    from task4_14_replay import simulate,audit
    target = base/"runs"/name(cell)
    if target.exists():
        return name(cell),verify(target,stamp,cell,deep)["wall_seconds"]
    require(not deep and stamp==digest(base/"protocol.json"),"Missing or incorrect run")
    temp = Path(mkdtemp(dir=base/"logs",prefix=target.name+"_"))
    start = perf_counter()
    info = simulate(cell,temp)
    elapsed = perf_counter()-start
    stats = audit(temp)
    info.update(stats=stats,wall_seconds=round(elapsed,4),protocol_sha256=stamp,
                audit_seconds=round(perf_counter()-start-elapsed,4))
    write_json(temp/"run.json",info)
    write_json(temp/"complete.json",dict(protocol_sha256=stamp,
               files={p.name:digest(p) for p in sorted(temp.iterdir())}))
    verify(temp,stamp,cell)
    temp.rename(target)
    return name(cell),info["wall_seconds"]


def parity(base,cell):
    """Compare all job fields using only original slot decisions as input."""
    from task4_14_replay import simulate,PARENT
    original = PARENT/cell[0]/"runs"/name(cell)
    saved = read_json(original/"complete.json")
    require(all(digest(original/k)==saved["files"][k] for k in ("slots.jsonl.gz","jobs.json")),
            "Original evidence drift")
    with TemporaryDirectory(dir=base/"logs") as loc:
        with gzip.open(original/"slots.jsonl.gz","rb") as stream:
            info = simulate(cell,Path(loc),stream)
            require(not stream.readline(),"Unconsumed slots")
        jobs = read_json(Path(loc)/"jobs.json")
        ref = read_json(original/"jobs.json")
        require(jobs==ref, "Service mismatch "+name(cell))
    return dict(run=name(cell),jobs=len(jobs),rows=info["clock_rows"],slot_events=info["decision_events"],
                slots_sha256=saved["files"]["slots.jsonl.gz"],exact_job_records=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--parity",action="store_true",help="Recalculate S0 and Joint from archived slots")
    a = parser.parse_args()
    base = a.base.resolve()
    os.environ.update(PYTHONHASHSEED="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="-1")
    plan = protocol()
    file = base/"protocol.json"
    if not file.exists():
        require(not a.verify and not (base/"runs").exists(),"Missing manifest")
        for d in ("runs","logs"):
            (base/d).mkdir(exist_ok=True,parents=True)
        (base/".gitignore").write_bytes(b"/runs/\n/logs/\n")
        write_json(file,plan)
    require(read_json(file)==plan,"Protocol changed, use a new --base")
    stamp = digest(file)
    cells = [(s,g,i,arm) for s,g in plan["cases"] for i in SEEDS for arm in plan["arms"]]
    print(len(cells),"new cells",stamp,flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if a.parity:
            check = [(s,g,SEEDS[0],k) for s,g in plan["cases"] for k in ("S0","Joint")]
            rows = [f.result() for f in [pool.submit(parity,base,c) for c in check]]
            data = dict(protocol_sha256=stamp,comparisons=rows,job_count=sum(x["jobs"] for x in rows))
            if a.verify:
                require(read_json(base/"parity.json")==data,"Parity evidence changed")
            else:
                write_json(base/"parity.json",data)
            print("Matched",data["job_count"],"complete job ledgers",flush=True)
            return
        tasks = {pool.submit(one,base,stamp,c,a.verify):c for c in cells}
        for i,fut in enumerate(as_completed(tasks),1):
            try:
                label,wall = fut.result()
            except Exception:
                print("Failed",tasks[fut],flush=True)
                for f in tasks:
                    f.cancel()
                raise
            print(i,label,wall,flush=True)
    require({d.name for d in (base/"runs").iterdir()}==set(map(name,cells)) and
            digest(file)==stamp and protocol()==plan,"Incomplete run or policy drift")


if __name__=="__main__":
    main()
