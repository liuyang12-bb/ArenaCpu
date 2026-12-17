"""Recompute committed service using a second implementation and check all progress and fees."""
from bisect import bisect_left
from collections import Counter
import csv
import gzip
import json
from math import isclose
import time
from unittest.mock import patch

import task3_9_slots as slots
import task4_9_audit as native
from task4_22_audit import srtf_phase, topology
from task4_14_replay import signature
from task4_13_verify import tables
from task4_5_verify import clocks,metrics,gain
from task4_4_verify import ci,draws
from task4_24d_stats import points,encode,KEYS
from task4_24b_curve import (BASE,MEASURE,SCENES,SEEDS,ARMS,CASES,SOURCES,freeze,digest,read_json,require,name)
from pathlib import Path
import argparse


def service(pts,b,two):
    xs,ys=map(list,zip(*pts))
    if two is not None:
        xs.append(2)
        ys.append(two)
    i=bisect_left(xs,b)
    require(0<i<len(xs),"Uncovered point")
    f=(b-xs[i-1])/(xs[i]-xs[i-1])
    return ys[i-1]*(1-f)+ys[i]*f


def check(c,curves,stamp):
    sc,group,s,arm=c
    d=BASE/"runs"/name(c)
    m=read_json(d/"run.json")
    receipt=read_json(d/"complete.json")
    src=SOURCES[sc]
    spec=read_json(src/"freeze.json")
    require(receipt["protocol_sha256"]==m["protocol_sha256"]==stamp and
            receipt["freeze_sha256"]==digest(src/"freeze.json") and
            [m[k] for k in ("scene","group","seed","arm")]==c and m["loader_per_gpu"]==spec["beta"]
            and m["route"]=="ends" and all(digest(d/k)==v for k,v in receipt["files"].items()),d.name)
    if arm=="SRTF-Tune":
        inp=spec["inputs"][f"m30_l3_s{s}"]
        require(m["freeze_sha256"]==receipt["freeze_sha256"] and
                all(m[k]==inp[k] for k in ("trace_sha256","labels_sha256","topology_sha256")) and
                m["active_cache"]==m["active_cpu"]==True and m["host_policy"]=="TUNE"
                and not m["ap_selected"] and not m["direct_only"],"SRTF-Tune drift")
        nodes=topology(src/"holdout/inputs"/f"m30_l3_s{s}"/"sim_cluster_spec.json")
        with patch.object(slots,"phases",srtf_phase):
            timing=slots.verify_slots(d,nodes)
    else:
        with patch.object(native,"BACKGROUND",src):
            nodes,timing=native.arrivals_and_slots(d,native.load_run(d))
        require(m["switches"]==("GQHCA" if arm=="Joint" else ""),"Frozen policy")
    jobs={r["job"]:r for r in read_json(d/"jobs.json")}
    data={j:clocks(r) for j,r in jobs.items()}
    rates=tables(src,digest(src/"freeze.json"),spec["beta"])
    count=Counter()
    with gzip.open(d/"rounds.jsonl.gz") as f:
        for row in map(json.loads,f):
            cpu,cache=Counter(),Counter()
            for e in row["running"]:
                j=jobs[e["job"]]
                for n,w,b,ram in e["nodes"]:
                    cpu[n]+=b
                    cache[n]+=ram
                    require(cpu[n]<=6*nodes[n][1]+1e-8 and cache[n]<=62.5*nodes[n][1]+1e-8,"Capacity")
                if arm=="SRTF-Tune":
                    require(sum(v[1] for v in e["nodes"])==4,"SRTF width")
                quota=tuple((w,b,ram) for _,w,b,ram in sorted(e["nodes"]))
                _,scalar,exact,frac,pipe,options=rates.scores("ends",j["model_key"],j["template"],e["gpu"],quota)
                plan=tuple(e["ap"]) if e["ap"] is not None else None
                old,gpu,_,shares=options[plan]
                require(e["pipe"]==pipe and (e["evidence"]=="exact")==exact and
                        all(isclose(e[k],v,rel_tol=1e-9) for k,v in
                            (("scalar",scalar),("fraction",frac),("gpu_samples_per_s",gpu))),"GPU or template")
                speed=gpu*frac
                if pipe:
                    if plan is None:
                        weights=[w/sum(x[0] for x in quota) for w,_,_ in quota]
                    else:
                        weights=dict((p,rho) for _,p,rho in candidates_for(j["model_key"],
                            len(quota),e["gpu"],quota[0][0]))[plan]
                    cap=min(service(curves[pipe],v,rates.clock[pipe][1])/r
                            for r,v in zip(weights,shares,strict=True) if r)
                    require(isclose(cap,e["host_cap"],rel_tol=1e-9),"Measured cap")
                    speed=min(speed,cap)
                    count["under_eighth"]+=any(0<v<.125 for v in shares)
                    count["over_one"]+=any(v>1 for v in shares)
                require(isclose(speed,e["effective_samples_per_s"],rel_tol=1e-9) and
                        (arm=="Joint" or e["ap"]==e["best_ap"]),"Speed mismatch")
                count["changed_service"]+=abs(old-speed)>1e-8
                count["job_rounds"]+=1
    require(len(jobs)==320 and count["job_rounds"]==timing["slot_job_rounds"],"Incomplete")
    result=dict(scene=sc,arm=arm,seed=s,signature=signature(jobs.values()),receipt=digest(d/"complete.json"),
                **{k:count[k] for k in ("job_rounds","changed_service","under_eighth","over_one")},
                **{k+"_s":v for k,v in metrics(data).items()})
    return result,list(data.values())


def candidates_for(m,h,g,w):
    return plans[m,f"{h}_{g}_{h}_n_{w}_d"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    info,stamp=freeze()
    raw=MEASURE/"measure"
    audit=read_json(MEASURE/"audit.json")
    done=read_json(raw/"complete.json")
    require(done["count"]==72 and done["plan"]==digest(raw/"plan.json") and
            done["trials"]==digest(raw/"trials.jsonl") and audit["measure_receipt"]==digest(raw/"complete.json")
            and audit["analysis"]==digest(Path(__file__).with_name("task4_24b_analyze.py")),"Measurement drift")
    if not info["trigger"]:
        print("No conditional experiment required")
        raise SystemExit(0)
    from task4_9_model import candidates
    plans=candidates()
    with (BASE.parent/"task4_24a/sources.csv").open(encoding="utf8",newline="") as f:
        reference={(r["scene"],int(r["seed"]),r["arm"]):r["inputs"] for r in csv.DictReader(f)}
    signatures={}
    runs,blocks,summary=[],{},[]
    for c in CASES:
        while not (BASE/"runs"/name(c)/"complete.json").exists():
            require(args.watch,"Missing "+name(c))
            time.sleep(8)
        r,b=check(c,info["curve"],stamp)
        sc,g,s,a=c
        require(signatures.setdefault(s,r["signature"])==r["signature"]==reference[sc,s,a],"Pairing")
        runs.append(r)
        blocks[sc,s,a]=b
        print(len(runs),name(c),flush=True)
    for sc in SCENES:
        dist={a:points([blocks[sc,s,a] for s in SEEDS],[tuple(range(8)),*draws(8)]) for a in ARMS}
        for a in ARMS[1:]:
            row=dict(scene=sc,control=a)
            for k in KEYS:
                x,y=dist["Joint"][k],dist[a][k]
                effect=[gain(t,u) for t,u in zip(x,y,strict=True)]
                lo,hi=ci(effect[1:])
                row.update({k+"_joint_s":x[0],k+"_control_s":y[0],k+"_drop_pct":effect[0],k+"_lo":lo,k+"_hi":hi})
            summary.append(row)
    for key,rows in (("runs.csv",runs),("summary.csv",summary)):
        if args.check:
            require((BASE/key).read_bytes()==encode(rows),"Changed "+key)
        else:
            (BASE/key).write_bytes(encode(rows))
