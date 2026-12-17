"""Task 4.20: paired Philly replays and realized-cost sweeps. No policy tuning."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task4_5_run import environment
from task4_19_inputs import ROOT,PARENT,ARMS,priorities,code,require,write_json,read_json,digest
from task4_16_host import Conditional
import task4_15_policy as baseline
import task4_20_source as source
from task4_20_trace import build

BASE = ROOT/"results/task4_20"
POOLS = {.125:"eighth", .25:"quarter", 1.:"one"}
COSTS = ("slot_reconfig_s","slot_startup_s","slot_reconfigs","ap_extra_s",
         "ap_switches","ap_topups","total_charge_s")


def design():
    historic=read_json(PARENT/"protocol.json")
    require(historic["code"]==code(historic["code"]) and
            digest(PARENT/"protocol.json")==read_json(PARENT/"audit.json")["protocol"],"Historical drift")
    cases={}
    for family in ("raw","norm","mix","quad"):
        real=family in ("raw","norm")
        seeds=list(source.SEEDS) if real else list(range(53101,53105))
        beta=.125 if family=="quad" else .25
        variants=[("1",1,0,beta),("half",.5,0,beta),("2",2,0,beta),("4",4,0,beta),
                  ("ap120",1,120,beta),("both",4,120,beta)]
        if real:
            variants.extend([("tight",1,0,.125),("loose",1,0,1.)])
        else:
            variants.append(("ap60",1,60,beta))
        for suffix,mult,ap,b in variants:
            cases[family+suffix]=dict(scene=family+str(int(b*1000)),family=family,beta=b,
                                      mult=mult,ap=ap,seeds=seeds if suffix in ("1","tight","loose") else seeds[:4])
    grid=[[k,s,a] for i in range(8) for k,v in cases.items() if i<len(v["seeds"])
          for s in [v["seeds"][i]] for a in ARMS]
    grid.sort(key=lambda c:(c[0] not in ("raw1","norm1","mix1","quad1"),))
    return dict(stage="task4_20",cells=grid,cases=cases,arms=list(ARMS),group="B",jobs=320,
                nominal_cpu=6,period_s=300,capacity=128,route="ends",queue="balanced",
                anchor="4.17 core6, Joint GQHCA vs S0, no forecast noise",
                clocks={"raw":"original gaps","norm":"target load 3, rounded up to full ticks",
                        "mix":"4.17 mix250","quad":"4.17 quad125"},
                accounting="First launch min(10*n,40); then max(new-slot fee * mult, explicit AP change floor); predictions frozen",
                primary="mean JCT reduction relative to S0 on raw1, threshold strictly above 20 percent",
                secondary=["mean of window P95","pooled P95","mean queue","window-level wins","cost sensitivity"],
                parent=digest(PARENT/"audit.json"),source=digest(source.MANIFEST),
                code=historic["code"]|code(("task4_19_inputs","task4_20_source","task4_20_trace","task4_20_run")))


def prepare(root,plan,stamp,verify):
    for scene in sorted({c["scene"] for c in plan["cases"].values()}):
        configs=[c for c in plan["cases"].values() if c["scene"]==scene]
        seeds=sorted({s for c in configs for s in c["seeds"]})
        family,beta=configs[0]["family"],configs[0]["beta"]
        clock={"raw":"raw","norm":"x3"}.get(family)
        old="quad125" if family=="quad" else "mix250"
        parent=PARENT/"inputs"/old
        oldspec=read_json(parent/"freeze.json")
        require(digest(parent/"freeze.json")==read_json(PARENT/"audit.json")["freeze"][old] and
                oldspec["modules"]==code(oldspec["modules"]) and oldspec["pools"][POOLS[beta]]==beta,
                "Changed parent inputs")
        folder=root/"inputs"/scene
        target=folder/"freeze.json"
        fresh=not target.exists()
        require(not fresh or not (verify or folder.exists()),"Incomplete freeze")
        inputs,levels={},{}
        for seed in seeds:
            key=f"m30_l3_s{seed}"
            dest=folder/"holdout/inputs"/key
            labels=folder/"holdout/levels"/f"balanced_s{seed}.json"
            if clock:
                inputs[key],blobs=build(source.entries(seed),seed,clock)
            else:
                inputs[key]=oldspec["inputs"][key]
                blobs={f.name:f.read_bytes() for f in (parent/"holdout/inputs"/key).iterdir()}
                require(all(inputs[key][k+"_sha256"]==digest(parent/"holdout/inputs"/key/file)
                            for k,file in (("topology","sim_cluster_spec.json"),("trace","simulate_trace_philly.csv"),
                                           ("labels","labels.json"))),"Parent payload drift")
            ranks=priorities(seed,2)
            if fresh:
                dest.mkdir(parents=True)
                for name,payload in blobs.items():
                    (dest/name).write_bytes(payload)
                write_json(labels,ranks)
            require(set(blobs)=={f.name for f in dest.iterdir()} and read_json(dest/"meta.json")==inputs[key]
                    and all((dest/name).read_bytes()==data for name,data in blobs.items())
                    and read_json(labels)==ranks,"Changed inputs "+key)
            levels[labels.name]=digest(labels)
            require(clock or oldspec["levels"][labels.name]==levels[labels.name],"Parent levels drift")
        pool=POOLS[beta]
        spec=dict(oldspec,stage="task4_20",scene=scene,beta=beta,pool=pool,protocol_sha256=stamp,
                  seeds=seeds,windows_per_panel=len(seeds),inputs=inputs,levels=levels,
                  trace_source=plan["source"] if clock else None,arrival_clock=clock or "synthetic",
                  parent_417=digest(parent/"freeze.json"),comparison="Joint vs S0, paired realized costs",
                  arms=[["datamix",pool,"B",s,a] for s in seeds for a in ARMS],
                  experiments=[[scene,"B",s,a] for s in seeds for a in ARMS])
        if fresh:
            write_json(target,spec)
        require(read_json(target)==spec,"Changed input freeze")


class Charged(Conditional):
    """Observe committed placements only. Do not change forecasts, LP, priority or assignment."""
    def snapshot(self,native):
        self.dest=self.e.events
        with patch.object(self.e,"events",self):
            super().snapshot(native)

    def write(self,line):
        row=json.loads(line)
        active={self.e.records[j.uuid]["job"]:self.e.records[j.uuid] for j in self.e.scheduler.running_job_queue}
        current={}
        for job in row["running"]:
            name,plan=job["job"],job["ap"]
            n=sum(w for _,w,_,_ in job["nodes"])
            rec=active[name]
            fee=rec["debt_s"]
            require(fee==(min(10*n,40) if job["changed"] else 0),"Unexpected base cost")
            if name not in self.last_ap:
                require(job["changed"],"Missing launch fee")
                self.cost["slot_startup_s"]+=fee
            else:
                fee=int(fee*self.cfg["mult"])
                self.cost["slot_reconfig_s"]+=fee
                self.cost["slot_reconfigs"]+=job["changed"]
                old=self.last_ap[name]
                if old is not None and plan is not None and old!=plan:
                    self.cost["ap_switches"]+=1
                    extra=max(0,self.cfg["ap"]-fee)
                    self.cost["ap_extra_s"]+=extra
                    self.cost["ap_topups"]+=bool(extra)
                    fee+=extra
            current[name]=plan
            self.cost["total_charge_s"]+=fee
            job["charge_s"]=rec["debt_s"]=fee
        self.last_ap=current
        return self.dest.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")


def folder(root,c):
    case,s,a=c
    return root/"runs"/f"{case}_B_{s}_{a}"


def replay(root,c,cfg,stamp):
    case,s,a=c
    parent=root/"inputs"/cfg["scene"]
    spec=read_json(parent/"freeze.json")
    cell=[cfg["scene"],"B",s,a]
    require(cell in spec["experiments"] and spec["protocol_sha256"]==stamp and
            baseline.SWITCHES[a]==("GQHCA" if a=="Joint" else ""),"Policy drift")
    work=root/"logs"/case
    for part in ("logs","runs"):
        (work/part).mkdir(parents=True,exist_ok=True)
    services=[]
    def factory(*args):
        svc=Charged(*args)
        svc.cost,svc.last_ap,svc.cfg=Counter(),{},cfg
        services.append(svc)
        return svc
    def save(path,info):
        if path.name=="run.json":
            svc,=services
            meta=spec["inputs"][f"m30_l3_s{s}"]
            info.update(stage="task4_20",scene=case,case_id=case,nominal_cpu=6,spread=0,flip=False,
                        node_cpu=svc.cpu_per_gpu,sensitive_pct=100*(1-meta["templates"]["low_sensitivity"]/320),
                        realized_cost={k:svc.cost[k] for k in COSTS})
        write_json(path,info)
    with patch.object(baseline,"Conditional",factory),patch.object(baseline,"write_json",save):
        baseline.run(parent,work,cell,stamp)
    src=work/"runs"/"_".join(map(str,cell))
    dest=folder(root,c)
    require(src.resolve().is_relative_to(root) and dest.resolve().is_relative_to(root)
            and not dest.exists(),"Unexpected destination")
    src.rename(dest)


def checked(root,c,stamp):
    case,s,a=c
    d=folder(root,c)
    receipt=read_json(d/"complete.json")
    cfg=read_json(root/"protocol.json")["cases"][case]
    require(receipt["protocol_sha256"]==stamp and
            receipt["freeze_sha256"]==digest(root/"inputs"/cfg["scene"]/"freeze.json") and
            all(digest(d/k)==v for k,v in receipt["files"].items()),"Changed run "+d.name)
    m,v=read_json(d/"metrics.json"),read_json(d/"run.json")
    require(m["stop_reason"]=="drained" and m["submitted"]==m["completed"]==320 and
            v["arm"]==a and v["scene"]==case and v["protocol_sha256"]==stamp,"Incomplete replay")
    return d.name,m["rounds"],v["wall_seconds"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--index",type=int)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--phase",choices=["pilot","base","all"],default="all")
    a=parser.parse_args()
    root=a.root.resolve()
    plan=design()
    protocol=root/"protocol.json"
    if not protocol.exists():
        require(not a.verify and a.index is None and not (root/"runs").exists(),"Missing frozen protocol")
        root.mkdir(parents=True,exist_ok=True)
        (root/".gitignore").write_bytes(b"/logs/\n/runs/\n")
        write_json(protocol,plan)
    require(read_json(protocol)==plan,"Frozen protocol or source changed")
    stamp=digest(protocol)
    if a.index is not None:
        c=plan["cells"][a.index]
        return replay(root,c,plan["cases"][c[0]],stamp)
    prepare(root,plan,stamp,a.verify)
    for f in ("logs","runs"):
        (root/f).mkdir(exist_ok=True)
    def task(i):
        c=plan["cells"][i]
        d=folder(root,c)
        if not d.exists():
            require(not a.verify,"Missing "+d.name)
            log=root/"logs"/(d.name+".log")
            with log.open("ab") as stream:
                p=subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                                  "--root",str(root),"--index",str(i)],env=environment(),
                                 stdout=stream,stderr=subprocess.STDOUT)
            if p.returncode:
                raise RuntimeError(d.name+" "+log.read_bytes()[-2200:].decode(errors="replace"))
        return checked(root,c,stamp)
    ids=[i for i,c in enumerate(plan["cells"]) if a.phase=="all" or
         (a.phase=="base" and c[0].endswith("1")) or
         (a.phase=="pilot" and c[0] in ("raw1","norm1","mix1","quadboth") and c[1] in (58001,53101))]
    print("Task 4.20",a.phase,stamp,len(ids),flush=True)
    errors=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        tasks=[pool.submit(task,i) for i in ids]
        for j,t in enumerate(as_completed(tasks),1):
            if t.exception():
                print(str(t.exception()),flush=True)
                errors.append(str(t.exception()))
            else:
                print(j,*t.result(),flush=True)
    require(not errors,"Failed runs: "+str(len(errors)))
    require(design()==plan,"Source drift")


if __name__=="__main__":
    main()
