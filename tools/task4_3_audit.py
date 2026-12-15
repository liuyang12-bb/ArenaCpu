"""Verify paired inputs, native physical ledgers, dynamic queue scores and donor actions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import gzip
from math import fsum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from task2_8_prepare import read_json,write_json,digest
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_9_slots import RESTART
import task4_2_audit as previous
from task4_2_priority_check import audit_order
import task4_3_release as release
import task4_3_matrix as m


def expected(job,remaining,rates,catalog,free,count,seed=None):
    """Independently recover the nominal per-GPU host limit and weighted service time."""
    table=rates[job["model_key"]]
    factor=catalog["templates"][job["template"]]["fractions"][catalog["cpu_per_gpu"].index(6)][0]
    host=job["k_samples_per_s"]*factor/job["requested_gpus"]
    single={k.split("_")[1]:min(host,v[0]) for k,v in table.items()
            if k.startswith("1_") and k.endswith("_1_n_1_d")}
    seconds=remaining/max(single.values())
    if free:
        weight={g:free[g]+1 for g in free.keys() & single.keys()}
        alternate=fsum(remaining/single[g]*v for g,v in weight.items())/sum(weight.values())
        unoccupied=sum(free.values())+1
        seconds=(unoccupied*seconds+count*alternate)/(unoccupied+count)
    if seed is not None:
        token="task43:"+str(seed)+":"+job["job"]
        seconds*=.7+.6*int(sha256(token.encode()).hexdigest()[:16],16)/(2**64-1)
    return seconds


def check_orders(path,run,stats,nodes,decisions,bridge,variant):
    dynamic=variant in ("dynamic","joint")
    noise=run.manifest["seed"] if run.manifest["policy"]=="noise" else None
    events={x["round"]:x for x in bridge["orders"]}
    batches=stats.get("priority_batches",0)
    require(len(events)==len(bridge["orders"])==batches and
            stats.get("pressure_batches",0)==(batches if dynamic else 0),"Bad order count")
    eligible={r["round"] for r in decisions if any(p["name"]==RESTART for p in r["phases"])}
    rates,catalog=read_json(previous.ORACLE/"gpu_rates.json"),read_json(previous.CATALOG)
    left={j:x["input_iter"]*x["batch"] for j,x in run.jobs.items()}
    capacity=Counter()
    for g,n in nodes.values():
        capacity[g]+=n
    pending,active=set(),{}
    changed=0
    with gzip.open(path/"rounds.jsonl.gz","rb") as stream:
        for row in map(loads,stream):
            t=row["round"]
            if t in eligible and len(pending)>1:
                require(t in events,"Missing eligible restart order")
                event=events.pop(t)
                free=capacity.copy()
                for j,entry in active.items():
                    if run.jobs[j]["completion_time_s"]>row["interval_start_s"]:
                        free[entry["gpu"]]-=sum(n[1] for n in entry["nodes"])
                measured=event.get("free",{})
                require(measured==(dict(free) if dynamic else {}),"Inconsistent free GPU count")
                scores={j:expected(run.jobs[j],left[j],rates,catalog,measured,len(pending),noise) for j in pending}
                changed+=audit_order(event,pending,set(active),scores)
            pending=set(row["pending"])
            active={e["job"]:e for e in row["running"]}
            for j,e in active.items():
                fee=min(40,10*sum(n[1] for n in e["nodes"])) if e["changed"] else 0
                left[j]=max(0.,e["remaining_iterations"]*run.jobs[j]["batch"]-
                            (300-fee)*e["effective_samples_per_s"])
    require(not events and changed==stats.get("priority_changed",0),"Wrong order changes")


def inspect(cell,base,plan):
    variant=plan["primary"] if cell.policy=="noise" else cell.policy
    path=m.folder(base,cell)
    pinned=plan["controls"]
    lookup=SimpleNamespace(ARMS=previous.m.ARMS,folder=m.folder,source=m.source,hold=m.hold)
    policy_checks=previous.policy_checks
    check_moves=previous.check_moves

    def policies(arm,stats):
        require(arm==cell.policy,"Wrong variant")
        policy_checks("share" if arm=="share" else "balance",stats)

    def controls(directory,root,arm,files,archived):
        if directory.parent.parent!=base:
            require(arm in ("share","priority") and pinned[directory.name]==files,"Unverified control")
        else:
            require(arm!="share" and directory.name not in pinned,"Control in new directory")

    def verify_moves(directory,run,stats,nodes):
        if variant=="share":
            return check_moves(directory,run,stats,nodes)
        bridge=read_json(directory/"bridge.json")
        require(bridge["arm"]==cell.policy and bridge["parent"]=="balance"
                and bridge.get("variant","priority")==variant,"Policy drift")
        with gzip.open(directory/"slots.jsonl.gz","rb") as f:
            decisions=list(map(loads,f))
        stats.update(previous.exchange_totals("balance",bridge["moves"],stats,decisions,nodes,run.jobs))
        check_orders(directory,run,stats,nodes,decisions,bridge,variant)
        if variant not in ("release","joint"):
            require(not bridge.get("releases") and not stats.get("release_trials"),"Unexpected donor trial")
        stats.update(release.verify(bridge.get("releases",[]),stats,decisions,run.jobs,nodes))

    with patch.object(previous,"m",lookup),patch.object(previous,"policy_checks",policies), \
            patch.object(previous,"check_moves",verify_moves),patch.object(previous,"check_archive",controls):
        row,files=previous.inspect(cell,base,plan["jobs"],pinned,{})
    for k in (*release.COUNTS,"release_budget_spent","priority_batches","priority_changed","pressure_batches"):
        row.setdefault(k,0)
    for key in ("schedule.json","slots.jsonl.gz") if variant=="share" else (
            "schedule.json","slots.jsonl.gz","bridge.json","targets.jsonl.gz","complete.json"):
        files[key]=digest(path/key)
    return dict(stage=plan["stage"],**row),files


def audit(base,arena,workers):
    plan=m.verify(base,arena)
    cells=m.cells(plan)
    actual=set((base/"runs").iterdir())
    expected_paths={m.folder(base,c) for c in cells if m.folder(base,c).parent==base/"runs"}
    require(actual==expected_paths and len(cells)==len(set(cells))==plan["cells"],"Run coverage")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=list(pool.map(partial(inspect,base=base,plan=plan),cells))
    rows=[r for r,_ in data]
    files={r["run"]:pins for r,pins in data}
    require(len(rows)==len(files)==len(cells) and plan==m.verify(base,arena),"Altered audit")
    cols=dict.fromkeys(k for row in rows for k in row)
    write_csv(base/"audit.csv",[cols|r for r in rows])
    result=dict(complete_matrix=True,freeze_sha256=digest(base/"freeze.json"),files=files,
                csv_sha256=digest(base/"audit.csv"),runs=len(rows),jobs=sum(x["jobs"] for x in rows),
                rounds=sum(x["rounds"] for x in rows),budget_violations=0,rate_mismatches=0,
                auditors={n:previous.code(n) for n in ("task4_3_audit","task4_3_release","task4_2_audit",
                    "task4_2_priority_check","task3_9_audit","task3_9_slots","task3_2_audit","task3_1_audit")})
    write_json(base/"audit.json",result)
    print(plan["stage"],len(rows),"audited runs",result["jobs"],"jobs",result["rounds"],"rounds")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    audit(a.base.resolve(),a.arena.resolve(),a.workers)
