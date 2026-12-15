"""Pin historic development controls, newly generated inputs and the development winner."""
import argparse
from pathlib import Path

from task2_8_prepare import ROOT,read_json,write_json,digest
from task3_1_audit import require
from task3_8_matrix import Cell,legacy,ARENA,folder as local
import task3_7_matrix as hold
import task4_2_matrix as old
from task4_3_policy import ARMS

BASE=ROOT/"results/task4_3"
PROTOCOL=ROOT/"docs/task4_3_protocol.md"
DEV=old.BASE/"pressure"
ARCH=old.BASE/"priority"
CONFIGS={"dev":(4301,4,320),"test":(4601,8,320),"short":(4701,3,160)}
FILES=("jobs.json","run.json","metrics.json","rounds.jsonl.gz")


def cells(plan):
    return tuple(Cell(30,3,6,s,p) for s in plan["seeds"] for p in plan["policies"])


def folder(base,c):
    if c.seed//100==43 and c.policy in ("share","priority"):
        return old.folder(ARCH,c)
    return hold.folder(base/"holdout",legacy(c)) if c.policy=="share" else local(base,c)


def source(base,c):
    if c.seed//100==43:
        return old.source(DEV,c)
    return hold.inputs(base/"holdout",legacy(c))


def audit_of(base):
    record=read_json(base/"audit.json")
    require(record["freeze_sha256"]==digest(base/"freeze.json") and record["complete_matrix"]
            and not record["budget_violations"] and not record["rate_mismatches"],"Unverified parent")
    return record


def selection(dev):
    """Only the audited, complete development runs supply the totals, never a test row."""
    plan=read_json(dev/"freeze.json")
    archive=audit_of(dev)
    require(plan["stage"]=="dev" and plan["seeds"]==list(range(4301,4305))
            and plan["policies"]==["share","priority",*ARMS] and archive["runs"]==20,"Incomplete development")
    totals={k:0 for k in ARMS}
    for c in cells(plan):
        if c.policy not in ARMS:
            continue
        path=folder(dev,c)
        require(digest(path/"jobs.json")==archive["files"][path.name]["jobs.json"],"Changed development jobs")
        rows=read_json(path/"jobs.json")
        require(len(rows)==320 and all(x["jct_s"]>0 for x in rows),"Unfinished development jobs")
        totals[c.policy]+=sum(x["jct_s"] for x in rows)
    return dict(winner=min(ARMS,key=totals.get),totals=totals,jobs=1280,
                audit_sha256=digest(dev/"audit.json"),freeze_sha256=digest(dev/"freeze.json"))


def build(base,arena,stage):
    first,n,jobs=CONFIGS[stage]
    seeds=list(range(first,first+n))
    frozen=read_json(ARCH/"freeze.json")
    pins=dict(frozen["modules"])
    for k in ("task4_3_matrix","task4_3_policy","task4_3_release","task4_3_run"):
        pins[k]=digest(ROOT/"tools"/(k+".py"))
    require(all(digest(ROOT/"tools"/(k+".py"))==v for k,v in pins.items()) and
            all(digest(arena/k)==v for k,v in frozen["official"].items()),"Reference code changed")
    fields=("task37_sha256","matrix37_sha256","versions","oracle","official")
    protocol=digest(PROTOCOL)
    policies=["share","priority",*ARMS]
    if stage=="dev":
        parent=read_json(DEV/"freeze.json")
        a,b=audit_of(DEV),audit_of(ARCH)
        require(b["references"]["pressure"]==digest(DEV/"audit.json"),"Changed pressure archive")
        refs={"share":a["files"],"priority":b["files"]}
        origin={"pressure":digest(DEV/"audit.json"),"priority":digest(ARCH/"audit.json")}
        pick=dict(winner="priority")
    else:
        import task4_3_holdout as inputs
        h=base/"holdout"
        parent=inputs.verify(h,arena)
        a=audit_of(h)
        refs={"share":{r["run"]:r["artifact_sha256"] for r in a["runs"]}}
        require(len(refs["share"])==n,"Missing controls")
        origin={"share":digest(h/"audit.json")}
        dev=(base if stage=="test" else base.parent)/"dev"
        fixed=read_json(dev/"freeze.json")
        require(fixed["modules"]==pins and fixed["protocol_sha256"]==protocol,"Development drift")
        pick=selection(dev)
        policies.append("noise")
    require(parent["seeds"]==seeds and all(parent[k]==frozen[k] for k in fields),"Input drift")
    plan=dict(stage=stage,primary=pick["winner"],selection=pick,seeds=seeds,policies=policies,
              jobs=jobs,mixes=[30],inputs=parent["inputs"],modules=pins,protocol_sha256=protocol,
              controls={},audit_sources=origin,**{k:parent[k] for k in fields})
    for c in cells(plan):
        src=source(base,c)
        info=plan["inputs"][src.name]
        require(info["jobs"]==jobs and info==read_json(src/"meta.json") and
                all(digest(src/file)==info[key+"_sha256"] for file,key in
                    ((hold.TRACE,"trace"),(hold.SPEC,"topology"),("labels.json","labels"))),"Changed inputs")
        if c.policy not in refs:
            continue
        path=folder(base,c)
        hashes=refs[c.policy][path.name]
        require(all(digest(path/k)==hashes[k] for k in FILES),"Changed control")
        plan["controls"][path.name]={k:hashes[k] for k in FILES}
    plan["cells"]=len(cells(plan))
    return plan


def verify(base=BASE,arena=ARENA):
    plan=read_json(base/"freeze.json")
    require(plan==build(base,arena,plan["stage"]),"Frozen manifest mismatch")
    return plan


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=CONFIGS)
    p.add_argument("--base",type=Path)
    p.add_argument("--arena",type=Path,default=ARENA)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    base=(args.base or (BASE if args.stage=="test" else BASE/args.stage)).resolve()
    if not args.verify:
        require(not (base/"freeze.json").exists() and not (base/"runs").exists(),"Use a new folder")
        base.mkdir(parents=True,exist_ok=True)
        write_json(base/"freeze.json",build(base,args.arena.resolve(),args.stage))
    plan=verify(base,args.arena.resolve())
    require(args.stage==plan["stage"],"Wrong stage")
    print(plan["stage"],plan["cells"],plan["primary"],digest(base/"freeze.json"))
