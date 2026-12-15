"""Gate analysis on paired inputs, work conservation, host contracts, slots and native budgets."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import load_run, signature
from task3_1_audit import audit_rows, require
from task3_2_allocate import Planner
from task3_2_audit import HostAudit
from task3_2_validate import code
from task3_3_audit import ORACLE
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_5_audit import view
import task3_8_audit as old
from task3_8_analysis import FILES, PAIRED_INPUTS
import task3_9_matrix as m
from task3_9_repeat_controls import rounds_digest
from task3_9_slots import verify_slots


def verify_contracts(row, jobs, nodes, rates, allocator):
    """Solve from the oracle and actual occupancy. Never trust the scheduler's projected rates."""
    groups=defaultdict(list)
    for e in row["running"]:
        for n,k,c,g in e["nodes"]:
            groups[n].append((e["job"], k, c, g, len(e["nodes"])))
    for n, members in groups.items():
        members.sort()
        device,cap=nodes[n]
        if allocator and len(members)>1 and all(x[4]==1 for x in members):
            specs=[]
            for j,k,*_ in members:
                r=jobs[j]
                rate=rates[r["model_key"]][f"1_{device}_1_n_{k}_d"][0]
                specs.append((k,r["template"],r["k_samples_per_s"]/r["requested_gpus"],rate))
            expected=allocator.solve(cap,tuple(specs))
        else:
            occ=sum(x[1] for x in members)
            expected=[(k*cap/occ*6,k*cap/occ*62.5) for _,k,*_ in members]
        for (_,_,cpu,ram,_),(c,r) in zip(members,expected,strict=True):
            old.check_value(cpu,c,"CPU contract")
            old.check_value(ram,r,"RAM contract")


def check_targets(row, targets, nodes):
    active={e["job"]:(e["gpu"],sum(p[1] for p in e["nodes"])) for e in row["running"]}
    requested=targets["targets"]
    require(requested and set(requested)<=active.keys()|set(row["pending"]), "Target before arrival or after end")
    require(all(g in {v[0] for v in nodes.values()} and n in (1,2,4,8,16) for g,n in requested.values()),
            "Unknown target")
    hits=sum(active.get(j)==tuple(goal) for j,goal in requested.items())
    require(hits==targets["hits"],"Target hit count differs from actual assignment")
    return Counter(hits=hits,targets=len(requested),target_pending=len(requested.keys()-active.keys()),
                   running_untargeted=len(active.keys()-requested.keys()),planned_events=1)


def native(path, run, nodes, rates, catalog):
    slots=verify_slots(path,nodes)
    arm=run.manifest["policy"]
    extra={}
    targets={}
    if arm!="share":
        require(run.manifest["execution_policy"]=="active" and run.manifest["move_ram"],"Inactive allocator")
        for field,key in (("bridge","bridge.json"),("targets","targets.jsonl.gz"),("slots","slots.jsonl.gz")):
            require(digest(path/key)==run.manifest[field+"_sha256"],"Stale "+key)
        with gzip.open(path/"targets.jsonl.gz","rb") as f:
            for item in map(loads,f):
                require(item["round"] not in targets,"Multiple targets in one round")
                targets[item["round"]]=item
        info=read_json(path/"bridge.json")
        require(info["arm"]==arm and info["lp"]["solves"]==len(targets)>0, "Missing LP decisions")
        require(arm=="target" or not info["events"].get("alternate_attempts"),"Extra search in native")
        extra.update(info["events"],host_allocation_wall_s=info["host_allocation_wall_s"])
    allocator=Planner(catalog,6,62.5,True) if arm!="share" else None
    host=HostAudit(view(run,"joint") if allocator else run,nodes,catalog,rates)
    counts=Counter()

    def observed(stream):
        for row in map(loads,stream):
            decision=targets.pop(row["round"],None)
            if decision:
                counts.update(check_targets(row,decision,nodes))
            verify_contracts(row,run.jobs,nodes,rates,allocator)
            yield row
    with gzip.open(path/"rounds.jsonl.gz","rb") as f:
        totals=audit_rows(run,host.verify(observed(f)))
    summary=host.summary()["all"]
    require(totals["active_job_rounds"]==slots["slot_job_rounds"]==summary["job_rounds"] and
            totals["changes"]==slots["slot_charges"] and
            summary["gpu_rounds"]==slots["slot_gpu_rounds"], "Inconsistent slots, execution or quotas")
    if allocator:
        require(not targets and counts["hits"]==extra.get("hits",0) and counts["targets"]==extra["targets"]
                and extra["events"]==slots["slot_decisions"],"Missing or extra decisions")
    guard=read_json(path/"swap_events.json")
    require(len(guard)==run.guards and all(e["unchanged"] and e["line"]==835 for e in guard),
            "Unchecked slot swap exception")
    extra.update(counts)
    return dict(**slots,**extra,**{k:summary[k] for k in ("min_speed_ratio","cpu_changed_job_rounds",
                "ram_changed_job_rounds","faster_job_rounds","slower_job_rounds")})


def verify_one(cell,base,controls):
    path=m.folder(base,cell)
    refpath=m.folder(base,cell._replace(policy="share"))
    nodes=topology(m.source(base,cell)/m.hold.SPEC)
    files={k:digest(path/k) for k in FILES}
    run=load_run(path)
    ref=load_run(refpath)
    info=run.manifest
    require(signature(info,cell._fields)==tuple(cell) and info["freeze_sha256"]==digest(path.parent.parent/"freeze.json")
            and signature(info,PAIRED_INPUTS)==signature(ref.manifest,PAIRED_INPUTS) and run.origin==ref.origin
            and info["rounds"]==ref.manifest["rounds"] and info["ram"]==62.5 and info["supply"]==1.1
            and len(run.jobs)==160 and sum(n for _,n in nodes.values())==128, "Unpaired replay")
    old.same_inputs(list(run.jobs.values()),ref.jobs)
    if cell.policy=="share":
        require(all(digest(path/k)==v for k,v in controls[path.name].items()),"Control changed")
    else:
        require(read_json(path/"complete.json")==dict(run_sha256=files["run.json"],
                freeze_sha256=info["freeze_sha256"]),"Unfinished run")
    rates,catalog=read_json(ORACLE/"gpu_rates.json"),read_json(CATALOG)
    if cell.policy=="free":
        with gzip.open(path/"rounds.jsonl.gz","rb") as f:
            totals=old.ledger(map(loads,f),run.jobs,ref.origin,nodes,rates,catalog,6,"staged")
        old.check_metrics(run.metrics,run.jobs,totals)
        require(info["planner_stats"]["solves"]==totals["solves"],"Staged solve count")
        more=dict(staged_solves=totals["solves"])
        if cell.seed<3900:
            archive=m.ROOT/"results/task3_8/holdout/probes/runs"/(path.name[:-4]+"staged")
            require(digest(archive/"jobs.json")==files["jobs.json"] and
                    rounds_digest(archive/"rounds.jsonl.gz")==rounds_digest(path/"rounds.jsonl.gz"),
                    "Legacy Staged replay drift")
            more["staged_identical"]=1
    else:
        for k in ("overhead","arena_commit","catalog_sha256","arena_db_sha256","fast_quiet","fast",
                  "input_map","executor_sha256","fast_sha256","guard_sha256","capped"):
            require(info[k]==ref.manifest[k],"Changed "+k)
        more=native(path,run,nodes,rates,catalog)
    evidence=run.metrics["gpu_rounds_by_lookup"]
    return dict(run=path.name,**cell._asdict(),jobs=len(run.jobs),rounds=run.metrics["rounds"],
                exact_gpu_rounds=evidence.get("exact",0),fallback_gpu_rounds=evidence.get("native_fallback",0),
                **more),files


def audit(base,arena,workers):
    frozen=m.verify(base,arena)
    cohort=m.cells(frozen["seeds"])
    ref=read_json(base/"holdout/audit.json")
    require(ref["complete_matrix"] and ref["cells"]==16 and ref["freeze_sha256"]==frozen["controls_sha256"]
            and not ref["budget_violations"] and not ref["rate_mismatches"],"Control audit missing")
    if frozen["seeds"][0]<3900:
        require(ref["repeat"]["identical"], "Legacy Share replay drift")
    require({m.folder(base,c) for c in cohort if c.policy!="share"}==
            {p for p in (base/"runs").iterdir() if p.is_dir()},"Unexpected run set")
    controls={r["run"]:r["artifact_sha256"] for r in ref["runs"]}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries=list(pool.map(partial(verify_one,base=base,controls=controls),cohort))
    rows=[v for v,_ in entries]
    keys=dict.fromkeys(k for row in rows for k in row)
    write_csv(base/"audit.csv",[keys | row for row in rows])
    result=dict(complete_matrix=True,freeze_sha256=digest(base/"freeze.json"),
                files={v["run"]:d for v,d in entries},runs=len(entries),slot_runs=sum("slot_charges" in r for r in rows),
                jobs=sum(r["jobs"] for r in rows),rounds=sum(r["rounds"] for r in rows),
                budget_violations=0,rate_mismatches=0,staged_repeated=sum(r.get("staged_identical",0) for r in rows),
                control_audit_sha256=digest(base/"holdout/audit.json"),csv_sha256=digest(base/"audit.csv"),
                auditors={n:code(n) for n in ("task3_9_audit","task3_9_slots","task3_8_audit","task3_2_audit","task3_1_audit")})
    write_json(base/"audit.json",result)
    print(base.name,result["runs"],"passed,",result["slot_runs"],"with native slot checks,",result["rounds"],"rounds")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    audit(a.base.resolve(),a.arena.resolve(),a.workers)
