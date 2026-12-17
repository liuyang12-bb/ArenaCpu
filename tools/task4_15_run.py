"""Task 4.15: closed-loop factorial controls in the Task 4.13 mixed scenario."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import gzip
import json
from pathlib import Path
import subprocess
import sys

from task2_8_prepare import ROOT,read_json,write_json,digest
from task4_4_verify import require
from task4_5_run import environment
from task4_7_matrix import code
from task4_15_policy import SWITCHES,run

BASE = ROOT/"results/task4_15"
SCENE = "w90-quad-125"
PARENT = ROOT/"results/task4_13/confirm"/SCENE
GROUPS = ("B","D")
SEEDS = tuple(range(53101,53109))
ARCHIVE = ("S0","Fixed","Joint")
NEW = ("Q","QCA","G","GHCA","GQCA","GQHA","GQ","GQH","GQA","GQC")


def protocol():
    from task3_3_audit import CATALOG,ORACLE
    from task4_9_model import TABLE,CLOCKS
    frozen = read_json(PARENT/"freeze.json")
    audit = read_json(PARENT.parent/"audit.json")
    require(audit["verified"] and audit["freeze"][SCENE]==digest(PARENT/"freeze.json") and
            code(frozen["modules"])==frozen["modules"] and
            digest(CATALOG)==frozen["oracle"]["catalog_sha256"] and
            digest(ORACLE/"gpu_rates.json")==frozen["oracle"]["gpu_rates_sha256"] and
            digest(TABLE)==frozen["strict_sha256"] and digest(CLOCKS)==frozen["trials_sha256"] and
            frozen["seeds"]==list(SEEDS) and frozen["beta"]==.125 and frozen["route"]=="ends" and
            set(NEW+ARCHIVE)==SWITCHES.keys(),"4.13 source drift")
    return dict(stage="task4_15",scene=SCENE,groups=list(GROUPS),seeds=list(SEEDS),arms=SWITCHES,
                reused=list(ARCHIVE),new=list(NEW),parent_sha256=digest(PARENT/"freeze.json"),
                audit_sha256=digest(PARENT.parent/"audit.json"),jobs=320,
                code=code(("task4_15_policy","task4_15_run","task4_15_fast")),
                primary="B, pooled mean JCT; D restricts only GPU layout scalars to direct entries",
                metrics=["mean_jct","p95_jct","mean_queue","p95_queue"],
                bootstrap=dict(draws=5000,unit="paired window",seed=3301),
                factors=dict(G="additional GPU targets, ranking, compact placement, exchange",
                             Q="shortest nominal time first within level",H="host feedback to GPU scoring",
                             C="active CPU assignment",A="AP reranking"),
                attribution="Two orders S0 to GQ, then all six orders GQ to Joint. Average within stage.",
                conditional=dict(C=["Joint","GQHA"],A=["Joint","Fixed"],Q=["Joint","GHCA"],
                                 H=["Joint","GQCA"],G=["GQCA","QCA"]),
                validation="Replay 53101 S0 and Joint with both data rules; exact per-job and per-slot match")


def name(cell):
    return "_".join(map(str,cell))


def cases(regression=False):
    if regression:
        return [(SCENE,g,SEEDS[0],k) for g in GROUPS for k in ("S0","Joint")]
    return [(SCENE,g,s,k) for g in GROUPS for k in NEW for s in SEEDS]


def check(base,cell,stamp):
    path = base/"runs"/name(cell)
    m = read_json(path/"run.json")
    done = read_json(path/"complete.json")
    require(tuple(m[k] for k in ("scene","group","seed","arm"))==cell and
            m["protocol_sha256"]==done["protocol_sha256"]==stamp and
            done["freeze_sha256"]==digest(PARENT/"freeze.json") and
            all(digest(path/k)==v for k,v in done["files"].items()),"Stale "+name(cell))
    return m


def parity(base,cell):
    name_ = name(cell)
    orig = PARENT/"runs"/name_
    new = base/"runs"/name_
    done = read_json(orig/"complete.json")
    require(all(digest(orig/k)==done["files"][k] for k in ("jobs.json","queues.json","slots.jsonl.gz",
            "rounds.jsonl.gz")),"Stale anchor")
    for file in ("jobs.json","queues.json"):
        require(read_json(orig/file)==read_json(new/file),name_+" "+file)
    sizes = {}
    for file in ("slots.jsonl.gz","rounds.jsonl.gz"):
        with gzip.open(orig/file,"rb") as a,gzip.open(new/file,"rb") as b:
            for idx,(x,y) in enumerate(zip(a,b,strict=True),1):
                if x==y:
                    continue
                left,right = json.loads(x),json.loads(y)
                if file=="slots.jsonl.gz":
                    # Count only actual searches in optimized replay.
                    for r in (left,right):
                        r.pop("phases")
                require(left==right,f"{name_} {file} row {idx}")
        sizes[file] = idx
    return dict(run=name_,jobs=320,matching_rows=sizes,matching_queues=True,
                acceleration=read_json(new/"run.json")["acceleration"])


def execute(root,regression,index,stamp,verify):
    folder = root/"regression" if regression else root
    cell = cases(regression)[index]
    if not (folder/"runs"/name(cell)).is_dir():
        require(not verify,"Missing "+name(cell))
        cmd = [sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"--base",str(root),
               "--index",str(index),"--stamp",stamp]+(["--parity"] if regression else [])
        log = folder/"logs"/(name(cell)+".log")
        with log.open("ab") as f:
            result = subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=environment())
        if result.returncode:
            raise RuntimeError(name(cell)+"\n"+log.read_bytes()[-2400:].decode(errors="replace"))
    m = check(folder,cell,stamp)
    return cell,m["wall_seconds"],parity(folder,cell) if regression else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--workers",type=int,default=11)
    p.add_argument("--parity",action="store_true")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--group",choices=GROUPS)
    p.add_argument("--arm",choices=NEW)
    p.add_argument("--index",type=int)
    p.add_argument("--stamp")
    args = p.parse_args()
    base = args.base.resolve()
    sub = base/"regression" if args.parity else base
    path = base/"protocol.json"
    if args.index is not None:
        require(digest(path)==args.stamp and read_json(path)==protocol(),"Stale launch")
        return run(PARENT,sub,cases(args.parity)[args.index],args.stamp)
    plan = protocol()
    if not path.exists():
        require(not args.verify and not (base/"runs").exists(),"Missing protocol")
        base.mkdir(exist_ok=True,parents=True)
        (base/".gitignore").write_bytes(b"/runs/\n/logs/\n/regression/\n")
        write_json(path,plan)
    require(read_json(path)==plan,"Use fresh directory after code changes")
    stamp = digest(path)
    if not args.verify:
        for d in ("logs","runs"):
            (sub/d).mkdir(exist_ok=True,parents=True)
    selected = [i for i,(_,g,s,k) in enumerate(cases(args.parity))
                if (not args.group or args.group==g) and (not args.arm or args.arm==k)]
    print("Task4.15",stamp,len(selected),"replays",flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(execute,base,args.parity,i,stamp,args.verify) for i in selected]
        for index,f in enumerate(as_completed(pending),1):
            try:
                cell,wall,record = f.result()
            except Exception:
                for task in pending:
                    task.cancel()
                raise
            print(index,name(cell),wall,flush=True)
            if args.parity:
                records.append(record)
    require(protocol()==plan==read_json(path),"Changed design")
    if args.parity and not args.group:
        result = dict(protocol_sha256=stamp,replays=sorted(records,key=lambda r:r["run"]))
        if args.verify:
            require(read_json(base/"parity.json")==result,"Stale regression")
        else:
            write_json(base/"parity.json",result)


if __name__=="__main__":
    main()
