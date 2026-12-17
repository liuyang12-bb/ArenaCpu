"""Task 4.13. Prespecified search over workloads, then a disjoint confirmation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT,digest,read_json,write_json
from task3_1_audit import require
import task4_10_run as old
import task4_10_resume as guard

BASE = ROOT/"results/task4_13"
SEARCH = (53001,53002)
FRESH = tuple(range(53101,53109))
ARMS = ("S0","Joint","Fixed")
BUDGET = {125:"eighth",250:"quarter",375:"three_eighths",500:"half",1000:"one"}
POOLS = {name:level/1000 for level,name in BUDGET.items()}
REFERENCE = "w60-normal-250"
# Per 160 jobs, [WRN,MoE,BERT] x [1,2,4 cards]. Keep all other generator rules.
NORMAL = {60:old.work.MIX["datamix"],
          75:((24,72,24),(5,14,5),(3,10,3)),
          90:((29,86,29),(2,5,1),(1,5,2)),
          100:((32,96,32),(0,0,0),(0,0,0))}
SHAPES = ("normal","dual","split","quad")


def counts(pct,width):
    def resize(row):
        n = sum(row)
        return {"normal":row,"dual":(0,n,0),"quad":(0,0,n),"split":(0,n//2,n-n//2)}[width]
    return tuple(map(resize,NORMAL[pct]))


def scenarios():
    # Cross image intensity with requests at the two tight budgets. Vary
    # the looser budgets at one matched 90% workload, not a full factorial.
    design = [(p,"normal",250) for p in NORMAL]
    design.extend((p,"normal",b) for p,b in ((90,125),(60,125),(100,125)))
    design.extend((90,"normal",b) for b in (375,500,1000))
    design.extend((p,w,b) for b in (250,125) for w in SHAPES[1:] for p in (90,100))
    return {f"w{pct}-{width}-{level}":dict(wrn=pct,width=width,pool=BUDGET[level],beta=level/1000,
            matrix=[list(r) for r in counts(pct,width)]) for pct,width,level in design}


SCENES = scenarios()


def protocol():
    return dict(stage="task4_13",scenes=SCENES,search=list(SEARCH),fresh=list(FRESH),reference=REFERENCE,
                route="ends",arms=list(ARMS),search_group="B",jobs=320,
                selection="Maximum pooled Joint vs S0 reduction and maximum Joint vs Fixed reduction; "
                "secondary metric breaks ties, then increasing scene ID. Confirm both in B and the JCT winner in D; "
                "also run the 60% reference in B on exactly the fresh seeds.",
                target="Joint vs S0 pooled mean JCT drop >30%; report paired CI, every window and AP gain separately",
                bootstrap=dict(draws=5000,seed=3301,unit="paired window",interval="percentile"),
                code=old.m.code(("task4_13_run","task4_13_select")),parent=digest(old.BASE/"freeze.json"))


def freeze(base,scene,groups,seeds,create=False):
    spec = SCENES[scene]
    pool = spec["pool"]
    matrix = tuple(tuple(r) for r in spec["matrix"])
    with (patch.object(old.work,"SEEDS",seeds),patch.object(old.work,"PANELS",{"datamix":seeds}),
          patch.dict(old.work.MIX,datamix=matrix), patch.dict(old.POOLS,POOLS),
          patch.object(old,"DESIGN",tuple(("datamix",pool,g,ARMS) for g in groups))):
        plan = old.freeze(base,create)
        plan["pools"] = dict(old.POOLS)
    parent = read_json(old.BASE/"freeze.json")
    require(all(plan[k]==parent[k] for k in ("modules","oracle","dp_service","official","strict_sha256",
            "trials_sha256","source_audit","parent_49")),"Changed 4.10 inputs or code")
    meta = list(plan["inputs"].values())
    for x in meta:
        require(x["templates"]=={"low_sensitivity":80,"cpu_sensitive":120,"cpu_cache_sensitive":120}
                and x["reference_fallback"]==0 and x["jobs"]==320 and
                x["models"]=={m:2*sum(r) for (m,_),r in zip(old.work.MODELS,matrix) if sum(r)} and
                x["cards"]=={str(c):2*sum(ns) for c,ns in zip((1,2,4),zip(*matrix)) if sum(ns)},
                "Wrong workload composition")
    plan["modules"].update(old.m.code(("task4_10_resume","task4_13_run","task4_13_select")))
    exp = [[scene,g,s,a] for g in groups for s in seeds for a in ARMS]
    plan.update(stage="task4_13",scene=scene,pool=pool,beta=spec["beta"],route="ends",
                windows_per_panel=len(seeds),experiments=exp,composition=spec,
                comparison="Joint vs S0; AP increment Joint vs Fixed",
                protocol_sha256=digest(base.parents[1]/"protocol.json"))
    return plan


def name(cell):
    return "_".join(map(str,cell))


def one(base,index,stamp):
    plan = read_json(base/"freeze.json")
    require(digest(base/"freeze.json")==stamp and digest(base.parents[1]/"protocol.json")==plan["protocol_sha256"],
            "Bad launch")
    cell = scene,group,seed,arm = plan["experiments"][index]
    pool = plan["pool"]
    require(plan["scene"]==scene==base.name and plan["beta"]==POOLS[pool] and
            plan["composition"]==SCENES[scene],"scene drift")
    def save(path,r):
        if path.name=="run.json":
            require(r["loader_per_gpu"]==plan["beta"],"loader mismatch")
            r.update(stage="task4_13",scene=scene,route="ends",read_mapping=["ends","pdt"],
                     ap_source="estimate_ratios",eligible_layouts="direct" if group=="D" else "native")
        write_json(path,r)
    with (patch.object(old,"name",lambda _:name(cell)),patch.object(guard,"write_json",save),
          patch.object(old.work,"PANELS",{"datamix":plan["seeds"]}),patch.dict(old.POOLS,POOLS)):
        guard.one(base,("datamix",pool,group,seed,arm),stamp)


def run(entry):
    base,stamp,index,cell = entry
    path = base/"runs"/name(cell)
    if not path.exists():
        log = base/"logs"/(name(cell)+".log")
        cmd = [sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"--base",str(base),
               "--index",str(index),"--stamp",stamp]
        with log.open("ab") as f:
            code = subprocess.run(cmd,env=old.environment(),stdout=f,stderr=subprocess.STDOUT).returncode
        if code:
            print(path.name,log.read_bytes()[-1800:].decode(errors="replace"),flush=True)
            raise RuntimeError(path.name)
        print(path.name,read_json(path/"run.json")["wall_seconds"],flush=True)
    done = read_json(path/"complete.json")
    info = read_json(path/"run.json")
    require([info[k] for k in ("scene","group","seed","arm")]==cell and info["stage"]=="task4_13"
            and done["freeze_sha256"]==stamp and all(digest(path/k)==v for k,v in done["files"].items()),
            "Stale cell "+path.name)


def matrix(root,phase,create):
    path = root/"protocol.json"
    if not path.exists():
        require(create and phase=="search","Missing protocol")
        root.mkdir(parents=True,exist_ok=True)
        (root/".gitignore").write_bytes(b"**/runs/\n**/logs/\n")
        write_json(path,protocol())
    require(read_json(path)==protocol(),"Stale protocol")
    if phase=="search":
        groups = {k:("B",) for k in SCENES}
        seeds = SEARCH
    else:
        from task4_13_select import selected
        groups = selected(root,create)
        seeds = FRESH
    windows,by_work,entries = {},{},[]
    for scene,which in groups.items():
        base = root/phase/scene
        path = base/"freeze.json"
        if not path.exists():
            require(create and not (base/"runs").exists(),"Requires fresh output")
            base.mkdir(parents=True,exist_ok=True)
            write_json(path,freeze(base,scene,which,seeds,True))
        plan = read_json(path)
        require(freeze(base,scene,which,seeds)==plan,"changed "+scene)
        for v in plan["inputs"].values():
            s = v["seed"]
            require(windows.setdefault(s,v["raw_sha256"])==v["raw_sha256"],"duration pairing")
            key = (scene.rsplit("-",1)[0],s)
            require(by_work.setdefault(key,v["trace_sha256"])==v["trace_sha256"],"budget pairing")
        if create:
            for d in ("logs","runs"):
                (base/d).mkdir(exist_ok=True)
        stamp = digest(path)
        entries.extend((base,stamp,i,c) for i,c in enumerate(plan["experiments"]))
    require(len(set(windows.values()))==len(seeds),"repeated window")
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--phase",choices=("search","confirm"),default="search")
    p.add_argument("--workers",type=int,default=11)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--index",type=int)
    p.add_argument("--stamp")
    args = p.parse_args()
    base = args.base.resolve()
    if args.index is not None:
        return one(base,args.index,args.stamp)
    entries = matrix(base,args.phase,not args.verify)
    print(args.phase,len(entries),digest(base/"protocol.json"),flush=True)
    if args.verify:
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,entries))
    require(matrix(base,args.phase,False)==entries,"Incomplete design")


if __name__=="__main__":
    main()
