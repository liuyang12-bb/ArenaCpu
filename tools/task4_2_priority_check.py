"""Audit the separate restart-order experiment against Balance, Arena and Transfer."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from itertools import groupby
from math import isclose,ceil
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
from task4_0_diagnostics import effect,size
import task4_2_matrix as m
import task4_2_audit as auditor
from task4_2_priority_run import stage,group,design,source,STAGES

folder0=m.folder
policy_checks=auditor.policy_checks


def audit_order(event,pending,active,seconds):
    before=event["before"]
    after=event["after"]
    ids=[x[0] for x in before]
    require(len(ids)==len(set(ids)) and set(ids)<=pending|active,"Duplicate or missing member")
    require({i for i,t,_ in before if t!="active"}==pending,"Waiting set mismatch")
    expect=[]
    for role,members in groupby(before,key=lambda x:x[1]):
        seq=list(members)
        require(role in ("active","blocker","pending"),"Unknown role")
        if role=="active":
            require(all(i in active and value is None for i,_,value in seq),"Moved a running job")
        else:
            require(all(value>0 and isclose(seconds[i],value,rel_tol=1e-8,abs_tol=1e-6)
                        for i,_,value in seq),"Remaining time mismatch")
            seq.sort(key=lambda x:x[2])
        expect.extend(i for i,_,_ in seq)
    require(expect==after,"Wrong restart order or changed rights")
    return int(ids!=after)


def verify_moves(path,run,stats,nodes):
    bridge=read_json(path/"bridge.json")
    require(bridge["arm"]=="priority" and bridge["parent"]=="balance","Wrong variant")
    checks={x["round"]:x for x in bridge["orders"]}
    require(len(checks)==len(bridge["orders"])==stats.get("priority_batches",0),"Missing queue audit")
    with gzip.open(path/"slots.jsonl.gz","rb") as f:
        decisions=list(map(loads,f))
    stats.update(auditor.exchange_totals("balance",bridge["moves"],stats,decisions,nodes,run.jobs))
    restarts={r["round"] for r in decisions if any(p["name"]=="_pending_jobs_restart_trial"
                                                 for p in r["phases"])}
    rates=read_json(auditor.ORACLE/"gpu_rates.json")
    catalog=read_json(auditor.CATALOG)
    initial={j:size(rec,rates,catalog) for j,rec in run.jobs.items()}
    seconds=initial.copy()
    pending,active=set(),set()
    changed=0
    with gzip.open(path/"rounds.jsonl.gz","rb") as f:
        for row in map(loads,f):
            t=row["round"]
            if t in restarts and len(pending)>1:
                require(t in checks,"Unlogged eligible restart")
                changed+=audit_order(checks.pop(t),pending,active,seconds)
            active=set()
            pending=set(row["pending"])
            for e in row["running"]:
                j=e["job"]
                active.add(j)
                fee=min(40,10*sum(n[1] for n in e["nodes"])) if e["changed"] else 0
                left=e["remaining_iterations"]-(300-fee)*e["effective_samples_per_s"]/run.jobs[j]["batch"]
                seconds[j]=initial[j]*max(0,left)/run.jobs[j]["input_iter"]
    require(not checks and changed==stats.get("priority_changed",0),"Restart ledger mismatch")


def inspect(cell,base,plan):
    name=group(cell)
    parent=stage(base.parent,name)
    def folder(path,c):
        return folder0(base if c.policy=="priority" else parent,c)
    def rules(arm,stats):
        require(arm=="priority","Wrong review target")
        policy_checks("balance",stats)
    # The supplementary arm inherits all Balance checks, including the time rejection rule.
    with patch.object(m,"folder",folder),patch.object(m,"source",source), \
            patch.object(auditor,"policy_checks",rules),patch.object(auditor,"check_moves",verify_moves):
        row,pins=auditor.inspect(cell,base,plan["inputs"][source(base,cell).name]["jobs"],{}, {})
    return dict(stage=name,**row),pins


def summarize(label,new,old):
    paired=[]
    for seed,sample in new.items():
        ref=old[seed]
        auditor.same_inputs(sample,{j["job"]:j for j in ref})
        a,b=[sum(j["jct_s"] for j in block) for block in (sample,ref)]
        paired.append(dict(**label,seed=seed,jobs=len(sample),total=a,control_total=b,
                           gain_pct=100*(1-a/b),saved_s=(b-a)/len(sample)))
    pairs=[(p["total"],p["control_total"]) for p in paired]
    estimate=effect(pairs) if len(pairs)>1 else dict(gain_pct=paired[0]["gain_pct"],
                                                      lo95=None,hi95=None,wins=int(pairs[0][0]<pairs[0][1]))
    row=dict(**label,windows=len(pairs),jobs=sum(len(x) for x in new.values()),**estimate)
    for prefix,samples in (("",new),("control_",old)):
        jobs=[j for window in samples.values() for j in window]
        n=len(jobs)
        levels=sorted(j["jct_s"] for j in jobs)
        row[prefix+"mean_jct_s"]=sum(levels)/n
        row[prefix+"p95_jct_s"]=levels[ceil(.95*n)-1]
        row[prefix+"mean_queue_s"]=sum(j["queue_s"] for j in jobs)/n
    for key in ("mean_jct","p95_jct","mean_queue"):
        row[key+"_saved_s"]=row["control_"+key+"_s"]-row[key+"_s"]
    return row,paired


def review(root,arena,workers):
    base=root/"priority"
    plan=read_json(base/"freeze.json")
    require(design(root,arena)==plan,"Changed inputs or policy")
    cells=[m.Cell(**c) for c in plan["schedule"]]
    require({folder0(base,c) for c in cells}==set((base/"runs").iterdir()),"Missing or extra cells")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=list(pool.map(partial(inspect,base=base,plan=plan),cells))
    rows=[x for x,_ in data]
    pins={x["run"]:f for x,f in data}
    keys=dict.fromkeys(k for x in rows for k in x)
    write_csv(base/"audit.csv",[keys|row for row in rows])
    references={}
    groups=defaultdict(lambda:defaultdict(dict))
    for name in STAGES:
        parent=stage(root,name)
        audit=read_json(parent/"audit.json")
        require(audit["complete_matrix"] and audit["freeze_sha256"]==plan["parents"][name]
                and not audit["budget_violations"] and not audit["rate_mismatches"],"Unverified parent")
        references[name]=digest(parent/"audit.json")
        for c in cells:
            if group(c)!=name:
                continue
            for arm in ("priority","balance","transfer","compact","share","burst"):
                path=folder0(base if arm=="priority" else parent,c._replace(policy=arm))
                files=pins if arm=="priority" else audit["files"]
                require(all(digest(path/k)==v for k,v in files[path.name].items()),"Different jobs")
                groups[name,c.mix][arm][c.seed]=read_json(path/"jobs.json")
    summary,pairs=[],[]
    for (name,mix),samples in groups.items():
        for ref in ("share","compact","transfer","balance","burst"):
            line,details=summarize(dict(stage=name,mix=mix,policy="priority",control=ref),
                                   samples["priority"],samples[ref])
            summary.append(line)
            pairs.extend(details)
    write_csv(base/"summary.csv",summary)
    write_csv(base/"pairs.csv",pairs)
    write_json(base/"audit.json",dict(post_hoc=True,complete_matrix=True,freeze_sha256=digest(base/"freeze.json"),
               auditors={k:auditor.code(k) for k in ("task4_2_priority_check","task4_2_audit","task3_9_audit")},
               references=references,files=pins,runs=len(rows),jobs=sum(r["jobs"] for r in rows),
               rounds=sum(r["rounds"] for r in rows),budget_violations=0,rate_mismatches=0,
               counts=auditor.aggregate(rows),output_sha256={k:digest(base/k) for k in
               ("audit.csv","summary.csv","pairs.csv")}))
    print("Verified priorities, physical execution and paired jobs",len(rows),"runs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--workers",type=int,default=4)
    options=p.parse_args()
    review(options.base.resolve(),options.arena.resolve(),options.workers)
