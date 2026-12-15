"""Locked 4.1 design. Development reuses 4.0, test and continuous replays have their own controls."""
import argparse
import csv
from pathlib import Path
from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task3_8_matrix import Cell, legacy, ARENA
import task4_0_matrix as previous
from task3_9_matrix import hold

BASE = ROOT/"results/task4_1"
PROTOCOL = ROOT/"docs/task4_1_protocol.md"
ARMS = ("density","reclaim","transfer")
CONFIGS = {"dev": (4001,4,160), "test": (4201,8,160), "stream": (4301,4,320)}


def cells(plan):
    return tuple(Cell(mix,3,6,seed,policy) for seed in plan["seeds"]
                 for mix in plan["mixes"] for policy in plan["policies"])


def folder(base,cell):
    if cell.seed<4200 and cell.policy in ("share","compact"):
        return previous.folder(previous.BASE,cell)
    return previous.folder(base,cell)


def archive(base,cell):
    return (previous.BASE if cell.seed<4200 else base)/"holdout"


def source(base,cell):
    return hold.inputs(archive(base,cell),legacy(cell))


def selection(dev):
    saved=read_json(dev/"analysis.json")
    require(saved["stage"]=="dev" and saved["audit_sha256"]==digest(dev/"audit.json") and
            saved["freeze_sha256"]==digest(dev/"freeze.json") and
            saved["output_sha256"]["summary.csv"]==digest(dev/"summary.csv"),"Changed development results")
    with (dev/"summary.csv").open(encoding="utf8") as f:
        means={r["policy"]:float(r["mean_jct_s"]) for r in csv.DictReader(f)
               if r["mix"]=="30" and r["control"]=="share" and r["scope"]=="all" and r["policy"] in ARMS}
    require(set(means)==set(ARMS),"Incomplete selection set")
    return dict(means=means,winner=min(ARMS,key=means.get),analysis_sha256=digest(dev/"analysis.json"))


def build(base,arena,stage):
    first,count,jobs=CONFIGS[stage]
    seeds=list(range(first,first+count))
    if stage=="dev":
        import task4_0_holdout as control
        archive_dir=previous.BASE/"holdout"
        previous.verify(previous.BASE,arena)
    else:
        archive_dir=base/"holdout"
        if stage=="test":
            import task4_1_holdout as control
        else:
            import task4_1_stream as control
    parent=control.verify(archive_dir,arena)
    if parent is None:
        parent=read_json(archive_dir/"freeze.json")
    check=read_json(archive_dir/"audit.json")
    require(check["complete_matrix"] and check["freeze_sha256"]==digest(archive_dir/"freeze.json")
            and not check["budget_violations"] and not check["rate_mismatches"],"Missing verified control")
    require(tuple(parent["seeds"][:count])==tuple(seeds),"Source windows changed")
    ref=read_json(previous.BASE/"freeze.json")
    require(ref["oracle"]==parent["oracle"],"Profile drift")
    pins={**ref["modules"],**{n:digest(ROOT/"tools"/(n+".py")) for n in
                            ("task4_1_matrix","task4_1_policy","task4_1_run","task4_1_exchange")}}
    require(all(digest(ROOT/"tools"/(n+".py"))==h for n,h in pins.items()) and
            all(digest(arena/n)==h for n,h in ref["official"].items()),"Code drift")
    if stage=="dev":
        pick=dict(winner="density",reused_audit_sha256=digest(previous.BASE/"audit.json"))
    else:
        root=base if stage=="test" else base.parent
        dev=root/"dev"
        design=read_json(dev/"freeze.json")
        require(design["modules"]==pins and design["protocol_sha256"]==digest(PROTOCOL),"Changed after development")
        pick=selection(dev)
    active=(pick["winner"],) if stage=="stream" else ARMS
    plan=dict(stage=stage,primary=dict(mix=30,load=3,cpu=6,policy=pick["winner"],control="share"),
              selection=pick,seeds=seeds,policies=["share","compact",*active],jobs=jobs,
              mixes=[30] if stage!="test" else [30,90],modules=pins,official=ref["official"],
              protocol_sha256=digest(PROTOCOL),controls_sha256=digest(archive_dir/"freeze.json"),
              control_audit_sha256=digest(archive_dir/"audit.json"),
              **{k:parent[k] for k in ("task37_sha256","matrix37_sha256","versions","oracle")})
    plan["cells"]=len(cells(plan))
    plan["inputs"]={source(base,c).name:parent["inputs"][source(base,c).name] for c in cells(plan)}
    require(all(v["jobs"]==jobs for v in plan["inputs"].values()),"Unexpected job count")
    return plan


def verify(base=BASE,arena=ARENA):
    plan=read_json(base/"freeze.json")
    require(plan==build(base,arena,plan["stage"]),"Frozen run changed")
    return plan


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=CONFIGS)
    p.add_argument("--base",type=Path)
    p.add_argument("--arena",type=Path,default=ARENA)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    base=(a.base or (BASE if a.stage=="test" else BASE/a.stage)).resolve()
    if not a.verify:
        require(not (base/"freeze.json").exists() and not (base/"runs").exists(),"Existing experiment")
        base.mkdir(parents=True,exist_ok=True)
        write_json(base/"freeze.json",build(base,a.arena.resolve(),a.stage))
    frozen=verify(base,a.arena.resolve())
    require(frozen["stage"]==a.stage,"Unexpected stage")
    print(a.stage,frozen["cells"],frozen["selection"],digest(base/"freeze.json"))
