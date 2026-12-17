"""Task 4.24C. Reuse exact signed cells and fill missing switches with the 4.15 executor."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import csv
from pathlib import Path
import subprocess
import sys

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task4_5_run import environment
from task4_7_matrix import code
import task4_15_run as prev
import task4_21c_run as old

DATA = ROOT/"results"
BASE = DATA/"task4_24c"
PROTOCOL = BASE/"protocol.json"
SCENES = {"W1":"w90-quad-250","W2":"w90-quad-125","W3":"w60-normal-250"}
ARMS = ("Joint","GQHA","GQCA","Fixed","GHCA","QCA","GQ")
SEEDS = tuple(range(53101,53109))
HOST = DATA/"host_scenarios_confirm"
CELLS = [[sc,"B",s,k] for sc in SCENES.values() for s in SEEDS for k in ARMS]


def source(c):
    return old.source(c)


def archive(c):
    if c[3] in ("Joint","Fixed"):
        return old.BASE
    if c[0]==SCENES["W2"]:
        return prev.BASE
    if c[0]==SCENES["W3"] and c[3] in ("GQCA","GQHA"):
        return HOST
    return None


def folder(c):
    base = archive(c)
    if base==old.BASE:
        return old.folder(c)
    return (base or BASE)/"runs"/prev.name(c)


def parent_rows():
    table = {}
    for parent in (old.BASE,prev.BASE,HOST):
        cert = read_json(parent/"audit.json")
        require(cert["verified"] and (cert.get("protocol") or cert["protocol_sha256"])==digest(parent/"protocol.json")
                and cert["uncompressed_sha256"]["runs.csv"]==digest(parent/"runs.csv"),"Unverified source")
        with (parent/"runs.csv").open(encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                c = [r["scene"],r["group"],int(r["seed"]),r["arm"]]
                if c in CELLS and archive(c)==parent:
                    require(r["run"]==prev.name(c) and r["run"] not in table,"Duplicate source")
                    table[r["run"]]=r
    require(len(table)==104,"Archive size")
    return table


def design():
    require(read_json(prev.BASE/"protocol.json")==prev.protocol() and
            read_json(old.BASE/"protocol.json")==old.plan(),"Policy drift")
    host = read_json(HOST/"protocol.json")
    require(host["code"]==code(host["code"]) and host["freeze"]==digest(source([SCENES["W3"]])/"freeze.json"),
            "Reference host controls")
    table = parent_rows()
    inputs = {}
    for w,sc in SCENES.items():
        path = source([sc])/"freeze.json"
        f=read_json(path)
        require(f["scene"]==sc and f["seeds"]==list(SEEDS) and f["beta"]==(.125 if w=="W2" else .25)
                and f["route"]=="ends" and f["periods"]["balanced"]==12 and code(f["modules"])==f["modules"],
                "Input drift")
        inputs[sc]=digest(path)
    for c in CELLS:
        if archive(c):
            require(digest(folder(c)/"complete.json")==table[prev.name(c)]["complete_sha256"],"Changed receipt")
    order = sorted((c for c in CELLS if not archive(c)),
                   key=lambda x:(x[2],("GQ","GQCA","GQHA","GHCA","QCA").index(x[3]),x[0]))
    return dict(stage="task4_24c",scenes=SCENES,arms={k:prev.SWITCHES[k] for k in ARMS},seeds=list(SEEDS),
                cells=CELLS,new=order,archive={prev.name(c):folder(c).relative_to(ROOT).as_posix()
                    for c in CELLS if archive(c)},frozen=inputs,code=code(("task4_24c_run","task4_15_policy",
                    "task4_15_run","task4_15_fast","task4_21c_run")),route="ends",cpu=6,cache=62.5,
                parents={d.name:{k:digest(d/k) for k in ("audit.json","runs.csv","protocol.json")}
                         for d in (prev.BASE,old.BASE,HOST)},group="B",jobs=320,priority_period=12,
                omissions=dict(GQHA="C",GQCA="H",Fixed="A",GHCA="Q",QCA="G+H",GQ="H+C+A"),
                extra="GQCA relative to QCA identifies G conditional on H being off",
                bootstrap=dict(draws=5000,seed=3301,unit="paired window",interval="percentile"),
                primary="pooled mean JCT; pooled p95 (nearest rank), first and total waiting times")


def receipt(c, stamp, refs):
    path = folder(c)
    done = read_json(path/"complete.json")
    m = read_json(path/"run.json")
    r = read_json(path/"metrics.json")
    if archive(c):
        require(digest(path/"complete.json")==refs[path.name]["complete_sha256"],"Unsigned parent")
    else:
        require(done["protocol_sha256"]==stamp==m["protocol_sha256"] and m["switches"]==prev.SWITCHES[c[-1]],
                "New policy switch drift")
    require([m[k] for k in ("scene","group","seed","arm")]==c
            and m["freeze_sha256"]==done["freeze_sha256"]==digest(source(c)/"freeze.json")
            and all(digest(path/name)==h for name,h in done["files"].items())
            and {"run.json","jobs.json","slots.jsonl.gz","rounds.jsonl.gz","queues.json","metrics.json"}
                <= done["files"].keys() and r["stop_reason"]=="drained" and r["completed"]==r["submitted"]==320,
            "Receipt mismatch "+path.name)
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--index",type=int)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.index is not None:
        spec=read_json(PROTOCOL)
        c=spec["new"][args.index]
        require(not archive(c) and code(spec["code"])==spec["code"] and
                digest(source(c)/"freeze.json")==spec["frozen"][c[0]],"Changed worker or trace")
        return prev.run(source(c),BASE,c,digest(PROTOCOL))
    spec=design()
    if not PROTOCOL.exists():
        require(not args.verify,"Missing protocol")
        BASE.mkdir(exist_ok=True)
        (BASE/".gitignore").write_bytes(b"/runs/\n/logs/\n/checks/\n")
        write_json(PROTOCOL,spec)
    require(read_json(PROTOCOL)==spec and args.workers>0,"Changed protocol")
    stamp=digest(PROTOCOL)
    refs=parent_rows()
    print(stamp,len(spec["new"]),flush=True)
    for sub in ("runs","logs","checks"):
        (BASE/sub).mkdir(exist_ok=True)

    def one(i):
        c=spec["new"][i]
        dst=folder(c)
        lock=BASE/"logs"/(dst.name+".active")
        if not dst.exists():
            require(not args.verify,"Missing "+dst.name)
            try:
                claim=lock.open("x")
            except FileExistsError:
                return dst.name,"busy"
            try:
                if not dst.exists():
                    log=BASE/"logs"/(dst.name+".log")
                    with log.open("ab") as f:
                        rc=subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                                           "--index",str(i)],env=environment(),stdout=f,stderr=subprocess.STDOUT)
                    if rc.returncode:
                        raise RuntimeError(dst.name+" "+log.read_bytes()[-2500:].decode(errors="replace"))
            finally:
                claim.close()
                lock.unlink()
        info=receipt(c,stamp,refs)
        return dst.name,info["wall_seconds"]

    ids=list(range(len(spec["new"])))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(one,i) for i in (reversed(ids) if args.reverse else ids)]
        for i,f in enumerate(as_completed(pending),1):
            if f.exception():
                for x in pending:
                    x.cancel()
            print(i,*f.result(),flush=True)
    for c in CELLS:
        if archive(c):
            receipt(c,stamp,refs)
    require(design()==spec,"Changed protocol")


if __name__=="__main__":
    main()
