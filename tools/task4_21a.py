"""Philly baselines with Task 4.20 inputs, default charges and frozen Task 4.14 adapters."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
import gzip
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from task2_8_prepare import ROOT,digest,read_json,write_json
from task4_4_verify import INPUTS,require
from task4_5_verify import clocks
from task4_7_matrix import code
import task4_14_replay as ext
from task4_20_run import BASE as PARENT, Charged,COSTS,environment,baseline
from task4_20_source import SEEDS

BASE=ROOT/"results/task4_21a"
OLD=ROOT/"results/task4_14"
ARMS=("S0","Joint","Fixed","Gavel-TP","Sia-MIP","AFS-L","AFS-Host")
FAMILIES={"raw250":"raw1","norm250":"norm1"}


def design():
    import scipy
    historical=read_json(OLD/"protocol.json")
    archived=read_json(PARENT/"protocol.json")
    receipt=read_json(PARENT/"audit.json")
    require(historical["modules"]==code(historical["modules"]) and historical["scipy"]==scipy.__version__
            and historical["python"]==sys.version.split()[0] and archived["code"]==code(archived["code"])
            and receipt["protocol"]==digest(PARENT/"protocol.json") and receipt["runs"]==288
            and digest(PARENT/"audit.json")==read_json(PARENT/"analysis.json")["audit"],"Control drift")
    for scene,k in FAMILIES.items():
        require(archived["cases"][k]==dict(family=scene[:-3],beta=.25,mult=1,ap=0,scene=scene,seeds=list(SEEDS))
                and digest(PARENT/"inputs"/scene/"freeze.json")==receipt["inputs"][scene],"Wrong parent panel")
    require(baseline.SWITCHES["Fixed"]=="GQHC" and baseline.SWITCHES["Joint"]=="GQHCA" and
            tuple(ext.ARMS[1:])==ARMS[3:],"Changed policies")
    cells=[[s,"B",i,a] for i in SEEDS for s in FAMILIES for a in ARMS]
    return dict(stage="task4_21a",cells=cells,windows=list(SEEDS),scenes=FAMILIES,arms=list(ARMS),
                reused=list(ARMS[:2]),jobs=320,cpu=6,beta=.25,route="ends",group="B",period=300,
                primary="Pooled mean JCT vs each baseline",secondary=["pooled P95","mean total queue"],
                loader="Frozen 4.20 service, physical on new slots only, no AP surcharge",
                audit_420=digest(PARENT/"audit.json"),protocol_414=digest(OLD/"protocol.json"),
                versions=historical["versions"],scipy=scipy.__version__,python=sys.version.split()[0],
                code=archived["code"]|historical["modules"]|code(("task4_21a","task4_15_audit","task4_20_audit")))


def name(cell):
    return "_".join(map(str,cell))


def original(scene,seed,arm):
    return PARENT/"runs"/name((FAMILIES[scene],"B",seed,arm))


def inputs(scene,group,seed):
    """Read only pre-scheduling fields, reconstruct them from the frozen trace and check both controls."""
    from task4_20_audit import check_philly
    parent=PARENT/"inputs"/scene
    freeze=read_json(parent/"freeze.json")
    d=parent/"holdout/inputs"/f"m30_l3_s{seed}"
    spec=freeze["inputs"][d.name]
    trace,hw,tags=[d/k for k in ("simulate_trace_philly.csv","sim_cluster_spec.json","labels.json")]
    pri=parent/"holdout/levels"/f"balanced_s{seed}.json"
    require(group=="B" and freeze["route"]=="ends" and freeze["beta"]==.25 and
            freeze["levels"][pri.name]==digest(pri) and spec==read_json(d/"meta.json")
            and all(digest(f)==spec[k+"_sha256"] for f,k in ((trace,"trace"),(hw,"topology"),(tags,"labels")))
            and digest(ext.CATALOG)==freeze["oracle"]["catalog_sha256"]
            and digest(ext.ORACLE/"gpu_rates.json")==freeze["oracle"]["gpu_rates_sha256"],"Input drift")
    labels=read_json(tags)
    nodes=ext.topology(hw)
    caps=dict(nodes.values())
    rates=ext.selection(group,read_json(ext.ORACLE/"gpu_rates.json"))
    jobs={}
    with trace.open(encoding="utf-8-sig",newline="") as f:
        lines=list(csv.DictReader(f))
    for i,r in enumerate(lines,1):
        j=f"job_{i:03d}"
        model,b,g,n=r["model_name"],int(r["batch_size"]),r["gpu_type"],int(r["num_gpu"])
        key=model.replace("__","_")+"_"+str(b)
        dk=ext.device(g,n,caps[g])
        v,exact=rates[key][dk]
        sec=round(b/v,3)
        work=int(r["num_iteration"])//5
        require(exact and v==b/sec and work>0,"Bad reference")
        jobs[j]=dict(job=j,arrive_round=max(0,(int(r["submission_time"])-301)//300),
                     batch=b,model_key=key,input_iter=work,family=model.split("__")[0],
                     requested_gpus=n,k_samples_per_s=v,reference_seconds=sec*work,reference_device_key=dk,
                     reference_source="requested_official_exact",template=labels[r["job_id"]],
                     remaining_iterations=float(work),changes=0,debt_s=0,queue_s=0)
    check_philly(seed,spec,lines,jobs)
    require(len(jobs)==len(labels)==320 and jobs.keys()==read_json(pri).keys(),"Coverage")
    for a in ARMS[:2]:
        src=original(scene,seed,a)
        require(ext.signature(read_json(src/"jobs.json"))==ext.signature(jobs.values()),"Unpaired "+src.name)
    return jobs,nodes,rates,freeze,spec


def fixed(root,cell,stamp):
    scene,_,seed,_=cell
    services=[]
    def service(*args):
        ctrl=Charged(*args)
        ctrl.cost,ctrl.last_ap,ctrl.cfg=Counter(),{},dict(mult=1,ap=0)
        services.append(ctrl)
        return ctrl
    def save(path,info):
        if path.name=="run.json":
            ctrl,=services
            info.update(stage="task4_21a",sensitive_pct=60.,spread=0,flip=False,nominal_cpu=6,
                        node_cpu=ctrl.cpu_per_gpu,realized_cost={k:ctrl.cost[k] for k in COSTS})
        write_json(path,info)
    with patch.object(baseline,"Conditional",service),patch.object(baseline,"write_json",save):
        baseline.run(PARENT/"inputs"/scene,root,cell,stamp)


def audit_fixed(path,cell):
    from task4_20_audit import slots_and_work,LaunchAudit,load_run,nominal,lp,tables
    scene,group,seed,arm=cell
    src=PARENT/"inputs"/scene
    base,nodes,_,freeze,spec=inputs(scene,group,seed)
    run=load_run(path)
    m=run.manifest
    require(m["switches"]=="GQHC" and m["active_cpu"] and m["host_aware"] and not m["ap_selected"]
            and not m["ap_forecast"] and m["improved_gpu"] and m["queue_mode"]=="short"
            and not m["direct_only"] and not m["move_ram"] and m["stage"]=="task4_21a"
            and m["loader_per_gpu"]==.25 and m["route"]=="ends" and m["rounds"]==spec["rounds"]
            and m["node_cpu"]==dict.fromkeys(nodes,6) and not run.metrics["gpu_runtime_modules"]
            and all(m[k+"_sha256"]==spec[k+"_sha256"] for k in ("trace","topology","labels"))
            and ext.signature(base.values())==ext.signature(read_json(path/"jobs.json")),"Fixed settings drift")
    rates=tables(src,m["freeze_sha256"],.25)
    initial=read_json(src/"holdout/levels"/f"balanced_s{seed}.json")
    seconds={j:nominal(r,rates.rates,rates.host,True) for j,r in run.jobs.items()}
    queue=LaunchAudit(run.jobs,initial,12,"short",seconds,read_json(path/"queues.json"))
    checks=slots_and_work(path,run,dict(mult=1,ap=0),nodes,queue)
    checks["rounds"]=run.metrics["rounds"]
    stats=lp.contracts(path,m,run.jobs,rates,checks)
    lp.targets(path,m,run.jobs,nodes,rates,lp.available(rates.rates,False),checks,stats)
    return dict(checks)|dict(stats)


def audit_external(root,cell,stamp,verify):
    path=root/"runs"/name(cell)
    with patch.object(ext,"inputs",inputs),patch.object(ext,"PARENT",PARENT/"inputs"):
        if not path.exists():
            require(not verify,"Missing baseline output")
            with TemporaryDirectory(dir=root/"logs") as temp:
                out=Path(temp)/"run"
                out.mkdir()
                start=perf_counter()
                m=ext.simulate(cell,out)
                wall=perf_counter()-start
                stats=ext.audit(out)
                m.update(stage="task4_21a",stats=stats,protocol_sha256=stamp,wall_seconds=wall)
                write_json(out/"run.json",m)
                write_json(out/"complete.json",dict(protocol_sha256=stamp,files={f.name:digest(f) for f in out.iterdir()}))
                require(out.resolve().is_relative_to(root) and path.resolve().is_relative_to(root),"Output path")
                out.rename(path)
        else:
            stats=ext.audit(path)
            require(stats==read_json(path/"run.json")["stats"],"External audit drift")
    return stats


def inspect(root,c,stamp,verify):
    scene,group,seed,arm=c
    reused=arm in ARMS[:2]
    path=original(scene,seed,arm) if reused else root/"runs"/name(c)
    if reused:
        ref=read_json(PARENT/"audit.json")
        check=PARENT/"checks"/(path.name+".json")
        require(ref["checks"][path.name]==digest(check) and read_json(check)["tag"]["marker"]==digest(path/"complete.json"),
                "Stale archived validation")
        inputs(scene,group,seed)
        stats=read_json(check)["stats"]
    elif arm=="Fixed":
        if not path.is_dir():
            require(not verify,"Missing Fixed")
            fixed(root,c,stamp)
        stats=audit_fixed(path,c)
    else:
        stats=audit_external(root,c,stamp,verify)
    meta=read_json(path/"run.json")
    complete=read_json(path/"complete.json")
    expected=FAMILIES[scene] if reused else scene
    require(complete["protocol_sha256"]==meta["protocol_sha256"]==(digest(PARENT/"protocol.json") if reused else stamp)
            and [meta[k] for k in ("scene","group","seed","arm")]==[expected,group,seed,arm]
            and all(digest(path/k)==v for k,v in complete["files"].items()),"Archive mismatch")
    stats=dict(stats)
    stats.setdefault("fallback_gpu_rounds",0)
    jobs=read_json(path/"jobs.json")
    require(stats["slot_gpu_rounds"]>=stats["job_rounds"]>0 and
            sum(t-w for t,w,_ in map(clocks,jobs))==300*stats["job_rounds"] and len(jobs)==320,"Bad clocks")
    obj=dict(cell=list(c),protocol=stamp,marker=digest(path/"complete.json"),reused=reused,
             jobs=digest(path/"jobs.json"),inputs=ext.signature(jobs),stats=stats)
    rec=root/"checks"/(name(c)+".json")
    if rec.exists() or verify:
        require(obj==read_json(rec),"Audit mismatch")
    else:
        write_json(rec,obj)
    return name(c),meta["wall_seconds"]


def parity(root,scene,seed,arm):
    """Re-execute frozen physical trajectories through the comparator's common service model."""
    src=original(scene,seed,arm)
    cell=(scene,"B",seed,arm)
    with patch.object(ext,"inputs",inputs),TemporaryDirectory(dir=root/"logs") as folder:
        with gzip.open(src/"slots.jsonl.gz","rb") as stream:
            m=ext.simulate(cell,Path(folder),stream)
            require(not stream.readline(),"Unconsumed decisions")
        jobs=read_json(Path(folder)/"jobs.json")
        require(jobs==read_json(src/"jobs.json"),"Service mismatch "+src.name)
        return dict(run=src.name,jobs=len(jobs),rows=m["clock_rows"],jobs_sha256=digest(src/"jobs.json"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--index",type=int)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--parity",action="store_true")
    args=p.parse_args()
    root=args.root.resolve()
    plan=design()
    proto=root/"protocol.json"
    if not proto.exists():
        require(args.index is None and not args.verify and not root.exists(),"Unsafe initial output")
        for d in ("runs","checks","logs"):
            (root/d).mkdir(parents=True)
        (root/".gitignore").write_bytes(b"/logs/\n/runs/\n")
        write_json(proto,plan)
    require(read_json(proto)==plan,"Changed experiment")
    stamp=digest(proto)
    if args.parity:
        results=[]
        for s in FAMILIES:
            for i in SEEDS:
                for a in ARMS[:2]:
                    results.append(parity(root,s,i,a))
        data=dict(protocol=stamp,results=results,jobs=sum(x["jobs"] for x in results))
        if args.verify:
            require(read_json(root/"parity.json")==data,"Parity drift")
        else:
            write_json(root/"parity.json",data)
        print("Matched replay service on",data["jobs"],"outcomes")
        return
    if args.index is not None:
        print(*inspect(root,plan["cells"][args.index],stamp,args.verify),flush=True)
        return
    def task(i):
        c=plan["cells"][i]
        if c[-1]!="Fixed":
            return inspect(root,c,stamp,args.verify)
        log=root/"logs"/(name(c)+".log")
        with log.open("ab") as output:
            r=subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                             "--root",str(root),"--index",str(i)]+(["--verify"] if args.verify else []),
                             env=environment(),stdout=output,stderr=subprocess.STDOUT)
        if r.returncode:
            raise RuntimeError(log.read_bytes()[-1800:].decode(errors="replace"))
        return name(c),read_json(root/"runs"/name(c)/"run.json")["wall_seconds"]
    # Adapter patches are process-local. Only dispatch Fixed in worker threads.
    from concurrent.futures import ProcessPoolExecutor
    ids=[i for i,c in enumerate(plan["cells"]) if not args.pilot or i<7]
    ids.sort(key=lambda i:plan["cells"][i][-1]!="Fixed")
    errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(inspect,root,plan["cells"][i],stamp,args.verify):i for i in ids
                 if plan["cells"][i][-1]!="Fixed"}
        with ThreadPoolExecutor(max_workers=1) as fixed_pool:
            futures.update({fixed_pool.submit(task,i):i for i in ids if plan["cells"][i][-1]=="Fixed"})
            for j,f in enumerate(as_completed(futures),1):
                if f.exception():
                    print("ERROR",plan["cells"][futures[f]],str(f.exception()),flush=True)
                    errors.append(f)
                else:
                    print(j,*f.result(),flush=True)
    if errors:
        errors[0].result()
    if not args.pilot:
        checks={name(c):digest(root/"checks"/(name(c)+".json")) for c in plan["cells"]}
        result=dict(protocol=stamp,checks=checks,runs=len(checks),reused=32,outcomes=320*len(checks))
        require(design()==plan,"Source drift")
        if args.verify:
            require(read_json(root/"audit.json")==result,"Summary drift")
        else:
            write_json(root/"audit.json",result)


if __name__=="__main__":
    os.environ.update(PYTHONHASHSEED="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="-1")
    main()
