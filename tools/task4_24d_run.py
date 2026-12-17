"""Fresh independent W1 and W2, identical draws across CPU budgets. No policy edits."""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import argparse
import csv
from io import StringIO
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, read_json, write_json, digest
from task3_1_audit import require
from task4_5_run import environment
from task4_7_matrix import code
import task4_13_run as maker
import task4_15_policy as joint

D = ROOT/"results/task4_24d"
P = D/"protocol.json"
SEEDS = tuple(range(62401,62409))
SCENES = ("w90-quad-250","w90-quad-125")
NATIVE = ("Joint","Fixed","S0")
EXTERNAL = ("SRTF-Tune","Sia-MIP","Gavel-TP","AFS-L","AFS-Host")
CASES = [[sc,"B",s,a] for a in NATIVE+EXTERNAL for s in SEEDS for sc in SCENES]


def source(sc):
    return D/"inputs"/sc


def path(c):
    return D/"runs"/maker.name(c)


def design():
    import task4_22_srtf as syn
    import task4_15_run as prev
    import task4_14_run as other
    proto = syn.design()
    require(proto==read_json(syn.FROZEN) and prev.protocol()==read_json(prev.BASE/"protocol.json")
            and other.protocol()==read_json(other.BASE/"protocol.json"),"Prior policy or oracle drift")
    mods = set(proto["code"])|set(other.MODULES)|{"task4_24d_run","task4_15_fast","task4_15_policy"}
    require(joint.SWITCHES["Joint"]=="GQHCA" and joint.SWITCHES["Fixed"]=="GQHC","policy")
    return dict(stage="task4_24d",seeds=list(SEEDS),scenes=list(SCENES),experiments=CASES,
                data="4.13 independent draws from the same empirical CDF. No new scenario selection",
                source_protocols={p.parent.name:digest(p) for p in (syn.FROZEN,prev.BASE/"protocol.json",
                                                                    other.BASE/"protocol.json")},
                modules=code(sorted(mods)),jobs=320,group="B",route="ends",slot_cost_s=[10,20,40,40,40],
                primary="Pooled all-job mean JCT, Joint vs S0 and SRTF-Tune, all windows retained",
                secondary=["Pooled P95","initial and total wait","Joint vs Fixed","other baselines"],
                bootstrap=dict(draws=5000,unit="paired windows",seed=3301),gpu_count=128)


def prepare(create):
    plan = design()
    if create:
        for sub in ["inputs","logs","runs","checks"]:
            (D/sub).mkdir(exist_ok=True,parents=True)
        if not P.exists():
            require(not any((D/"runs").iterdir()),"Results predate freeze")
            write_json(P,plan)
    require(plan==read_json(P),"Protocol drift")
    old = read_json(ROOT/"results/task4_13/confirm/w90-quad-125/freeze.json")
    occupied = {r["raw_sha256"] for r in old["inputs"].values()}
    paired = {}
    for sc in SCENES:
        here = source(sc)
        target = here/"freeze.json"
        here.mkdir(exist_ok=True,parents=True)
        spec = maker.freeze(here,sc,("B",),SEEDS,create and not target.exists())
        require(all(spec[k]==old[k] for k in ("oracle","modules","source_audit","pools","dp_service",
              "strict_sha256","trials_sha256","route","periods")) and spec["beta"]==(.25 if sc==SCENES[0] else .125),
              "Reference changed")
        spec.update(stage="task4_24d",experiments=[c for c in CASES if c[0]==sc])
        for m in spec["inputs"].values():
            require(m["raw_sha256"] not in occupied and m==paired.setdefault(m["seed"],m),"Unpaired")
        if create and not target.exists():
            write_json(target,spec)
        require(read_json(target)==spec,"Input drift")
    require(len(set(x["raw_sha256"] for x in paired.values()))==8 and
            read_json(source(SCENES[0])/"freeze.json")["levels"]==
            read_json(source(SCENES[1])/"freeze.json")["levels"],"Repeated draw or priority drift")
    return digest(P)


def receipt(c,stamp):
    d = path(c)
    r = read_json(d/"run.json")
    done = read_json(d/"complete.json")
    require(done["protocol_sha256"]==r["protocol_sha256"]==stamp and
            [r[k] for k in ("scene","group","seed","arm")]==c and
            r["loader_per_gpu"]==(.25 if c[0]==SCENES[0] else .125) and
            r["route"]=="ends" and r["overhead"]=="arena" and
            all(digest(d/f)==v for f,v in done["files"].items()),"Bad receipt "+d.name)
    if c[-1] in NATIVE:
        m = read_json(d/"metrics.json")
        require(r["switches"]==joint.SWITCHES[c[-1]] and m["completed"]==m["submitted"]==320 and
                m["stop_reason"]=="drained" and done["freeze_sha256"]==digest(source(c[0])/"freeze.json"),
                "Native settings")
    return round(r["wall_seconds"],2)


def native(c,stamp,verify):
    if not path(c).exists():
        require(not verify,"Missing "+path(c).name)
        log = D/"logs"/(path(c).name+".log")
        with log.open("ab") as f:
            rc = subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                                 "--index",str(CASES.index(c)),"--stamp",stamp],env=environment(),
                                stdout=f,stderr=subprocess.STDOUT)
        require(not rc.returncode,path(c).name+" "+log.read_bytes()[-1500:].decode(errors="replace"))
    return path(c).name,receipt(c,stamp)


def signatures(stamp,verify):
    from task4_14_replay import signature
    f = StringIO()
    w = csv.writer(f,lineterminator="\n")
    w.writerow(["scene","group","seed","arm","inputs"])
    paired = {}
    for c in CASES:
        if c[-1] not in NATIVE:
            continue
        receipt(c,stamp)
        s = signature(read_json(path(c)/"jobs.json"))
        require(s==paired.setdefault(c[2],s),"Native signature")
        w.writerow(c+[s])
    table = D/"inputs/runs.csv"
    if not verify and not table.exists():
        table.write_bytes(f.getvalue().encode())
    require(table.read_bytes()==f.getvalue().encode(),"Signature changed")


def external(c,stamp,verify):
    import task4_14_replay as sim
    import task4_14_run as other
    import task4_22_srtf as syn
    require(not verify or path(c).exists(),"Missing external run")
    with patch.object(sim,"PARENT",D/"inputs"):
        if c[-1]=="SRTF-Tune":
            with (patch.object(syn,"BASE",D),patch.object(syn,"inputs",sim.inputs),
                  patch.object(syn,"SOURCES",{s:source(s) for s in SCENES})):
                syn.run(c,stamp)
        else:
            other.one(D,stamp,tuple(c),False)
    return path(c).name,receipt(c,stamp)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--index",type=int)
    p.add_argument("--stamp")
    p.add_argument("--phase",choices=("freeze","native","external","all"),default="all")
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.index is not None:
        c=CASES[a.index]
        plan=read_json(P)
        require(digest(P)==a.stamp and plan["modules"]==code(plan["modules"]) and c[-1] in NATIVE and
                c==plan["experiments"][a.index] and read_json(source(c[0])/"freeze.json")["protocol_sha256"]==a.stamp,
                "Bad launch")
        return joint.run(source(c[0]),D,c,a.stamp)
    stamp=prepare(not a.verify)
    print(stamp,"frozen",flush=True)
    for phase,arms,executor,fn in (("native",NATIVE,ThreadPoolExecutor,native),
                                   ("external",EXTERNAL,ProcessPoolExecutor,external)):
        if a.phase not in (phase,"all"):
            continue
        if phase=="external":
            signatures(stamp,a.verify)
        with executor(max_workers=a.workers) as ex:
            pending=[ex.submit(fn,c,stamp,a.verify) for c in CASES if c[-1] in arms]
            for i,f in enumerate(as_completed(pending),1):
                if f.exception():
                    for t in pending:
                        t.cancel()
                print(phase,i,*f.result(),flush=True)
    require(digest(P)==stamp,"Changed protocol")


if __name__=="__main__":
    main()
