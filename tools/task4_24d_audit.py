"""Independently check committed resources and clocks, then export the fresh-pair ledger."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
import time
from unittest.mock import patch

import task4_14_replay as sim
import task4_15_audit as au
import task4_22_audit as tune
from task4_14_stats import INPUTS, OUTCOMES
from task4_5_verify import metrics, clocks
from task4_24d_run import (D,P,CASES,NATIVE,SCENES,SEEDS,source,path,receipt,code,digest,
                            read_json,write_json,prepare,require)

CHECK = ("task4_24d_audit","task4_15_audit","task4_14_stats","task4_5_verify",
         "task4_14_replay","task4_10_audit","task4_9_audit","task4_5_audit",*tune.CHECKERS)


def examine(c,stamp,sign,verify):
    sc,g,s,arm = c
    d,src = path(c),source(sc)
    wall = receipt(c,stamp)
    m = read_json(d/"run.json")
    spec = read_json(src/"freeze.json")
    records = read_json(d/"jobs.json")
    data = sorted(records,key=lambda j:j["job"])
    jobs = {r["job"]:r for r in data}
    mark = sim.signature(data)
    paired = spec["inputs"][f"m30_l3_s{s}"]
    loc = src/"holdout/inputs"/f"m30_l3_s{s}"
    labels = read_json(loc/"labels.json")
    with (loc/"simulate_trace_philly.csv").open(encoding="utf-8-sig",newline="") as f:
        for i,(job,r) in enumerate(zip(data,csv.DictReader(f),strict=True)):
            require(job["job"]==f"job_{i+1:03}" and 5*job["input_iter"]==int(r["num_iteration"])
                    and job["arrive_round"]==max(0,(int(r["submission_time"])-301)//300)
                    and job["model_key"]==r["model_name"].replace("__","_")+"_"+r["batch_size"]
                    and job["requested_gpus"]==int(r["num_gpu"])==4
                    and job["template"]==labels[r["job_id"]]
                    and job["reference_device_key"].split("_")[1]==r["gpu_type"],"Mismatch "+d.name)
    times = {k:clocks(r) for k,r in jobs.items()}
    require(len(times)==320 and spec["protocol_sha256"]==stamp,"Incomplete input")
    tag = dict(receipt=digest(d/"complete.json"),source=digest(src/"freeze.json"),sign=sign)
    cache = D/"checks"/(d.name+".audit.json")
    if cache.exists() and not verify and read_json(cache)["tag"]==tag:
        events = read_json(cache)["events"]
    else:
        if arm in NATIVE:
            nodes = sim.topology(loc/"sim_cluster_spec.json")
            with patch.object(au.legacy,"BACKGROUND",src),patch.object(au.legacy,"check_service",au.check_service):
                checks=au.legacy.verify(d)
            rates=au.tables(src,tag["source"],spec["beta"])
            stats=au.contracts(d,m,jobs,rates,checks)
            if arm!="S0":
                au.targets(d,m,jobs,nodes,rates,au.available(rates.rates,False),checks,stats)
        elif arm=="SRTF-Tune":
            with patch.object(tune,"BASE",D),patch.object(tune,"SOURCES",{sc:src}):
                stats=tune.audit(c,stamp,sign,"verify" if verify else True)
            checks=dict(slot_gpu_rounds=stats["gpu_rounds"],slot_charge_s=stats["slot_charge_s"])
            stats["input_binding_actual"]=stats["bound"]
        else:
            # The external 4.14 runner always audits before writing a receipt.
            stats=checks=m["stats"]
            if verify:
                with patch.object(sim,"PARENT",D/"inputs"):
                    require(stats==sim.audit(d),"External ledger mismatch "+d.name)
        events = dict(job_rounds=stats["job_rounds"],gpu_rounds=checks["slot_gpu_rounds"],
                      bound=stats.get("input_binding_actual",0),nondefault=stats.get("nondefault_decisions",0),
                      fallback_gpu_rounds=stats.get("fallback_gpu_rounds",0),charge_s=checks["slot_charge_s"])
        if verify:
            require(read_json(cache)==dict(tag=tag,events=events),"Cache drift")
        else:
            write_json(cache,dict(tag=tag,events=events))
    active = sum((j-q)//300 for j,q,_ in times.values())
    last = max(j["completion_time_s"] for j in data)
    require(active==events["job_rounds"] and active<=events["gpu_rounds"]<=128*(last//300-1),
            "Resource count drift "+d.name)
    key = dict(scene=sc,seed=s,arm=arm)
    run = dict(**key,inputs=mark,raw_sha256=paired["raw_sha256"],complete_sha256=tag["receipt"],
               wall_s=wall,rounds=last//300-1,**events,**{k+"_s":v for k,v in metrics(times).items()})
    return run,[{**key,**{k:j[k] for k in (*INPUTS,*OUTCOMES)}} for j in data]


def save(name,rows,verify):
    f=StringIO()
    writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw=f.getvalue().encode()
    p=D/name
    if verify:
        require((gzip.decompress(p.read_bytes()) if name.endswith(".gz") else p.read_bytes())==raw,name)
    else:
        p.write_bytes(gzip.compress(raw,mtime=0) if name.endswith(".gz") else raw)
    return sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    stamp=prepare(False)
    sign=code(sorted(set(CHECK)))
    todo=CASES.copy()
    done={}
    while todo:
        ready=[c for c in todo if (path(c)/"complete.json").exists()]
        if not ready:
            require(args.watch,"Missing "+str(todo[0]))
            time.sleep(8)
            continue
        for c in ready:
            done[tuple(c)]=examine(c,stamp,sign,args.verify)
            todo.remove(c)
            print(len(done),path(c).name,flush=True)
    jobs,runs,seen=[],[],{}
    for c in CASES:
        r,rows=done[tuple(c)]
        require(r["inputs"]==seen.setdefault(c[2],r["inputs"]),"Paired source changed")
        jobs.extend(rows)
        runs.append(r)
    require(len(runs)==128 and len(jobs)==40960 and len(set(seen.values()))==8 and digest(P)==stamp,
            "Wrong matrix")
    hashes={n:save(n,x,args.verify) for n,x in (("runs.csv",runs),("jobs.csv.gz",jobs))}
    doc=dict(protocol_sha256=stamp,code=sign,uncompressed_sha256=hashes,verified=True,
             paired_inputs=seen,executions=len(jobs),runs=len(runs),seed_count=len(SEEDS))
    if args.verify:
        require(json.loads(json.dumps(doc))==read_json(D/"audit.json"),"Stale audit")
    else:
        write_json(D/"audit.json",doc)


if __name__=="__main__":
    main()
