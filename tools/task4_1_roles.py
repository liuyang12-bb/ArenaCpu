"""Describe the workload shift and who gained or lost time with paired resizing.

Roles depend on the treatment. Differences within roles are accounting terms
for the entire replay, never estimates of the causal effect of one move.
"""
import argparse
from collections import Counter
from math import ceil, isclose
from pathlib import Path
from statistics import median

from task2_8_prepare import digest, read_json, write_json
from task3_1_audit import require
from task3_3_load import write_csv
import task4_1_matrix as m


def concentration(values):
    ordered=sorted(values)
    n=len(ordered)
    k=ceil(n/100)
    require(n>0 and min(ordered)>0,"Missing or nonpositive duration")
    return dict(jobs=n,mean_s=sum(ordered)/n,median_s=median(ordered),
                p95_s=ordered[ceil(.95*n)-1],max_s=ordered[-1],
                longest_count=k,longest_share_pct=100*sum(ordered[-k:])/sum(ordered))


def checked(path, audit):
    for key in ("jobs.json","run.json"):
        require(digest(path/key)==audit["files"][path.name][key],"Changed "+str(path/key))
    return {j["job"]:j for j in read_json(path/"jobs.json")}


def source(profile, base, label):
    plan=read_json(base/"freeze.json")
    audit=read_json(base/"audit.json")
    require(audit["freeze_sha256"]==digest(base/"freeze.json"),"Stale audit")
    times=[]
    for cell in profile.cells(plan):
        if cell.policy=="share" and cell.mix==30:
            group=checked(profile.folder(base,cell),audit)
            times.extend(j["reference_seconds"] for j in group.values())
    require(len(times)==plan["jobs"]*len(plan["seeds"]),"Missing source")
    return dict(dataset=label,**concentration(times))


def classify(jobs, moves):
    counts={k:Counter() for k in jobs}
    for move in moves:
        require(move["donor"]!=move["receiver"] and all(move[k] in jobs for k in ("donor","receiver")),
                "Unknown participant")
        for k in ("donor","receiver"):
            counts[move[k]][k]+=1
    for j,c in counts.items():
        role="both" if len(c)==2 else next(iter(c),"neither")
        yield j,role,c["donor"],c["receiver"]


def summarize(rows, **labels):
    require(bool(rows),"Empty role accounting")
    denom=sum(r["control_jct_s"] for r in rows)
    saved=sum(r["saved_s"] for r in rows)
    results=[]
    for role in ("donor","receiver","both","neither"):
        group=[r for r in rows if r["role"]==role]
        def total(k):
            return sum(r[k] for r in group)
        net=total("saved_s")
        results.append(dict(**labels,role=role,jobs=len(group),gives=total("gives"),takes=total("takes"),
                            earlier=sum(r["saved_s"]>0 for r in group),later=sum(r["saved_s"]<0 for r in group),
                            mean_saved_s=net/len(group) if group else None,
                            total_saved_s=net,total_queue_saved_s=total("queue_saved_s"),
                            total_run_saved_s=net-total("queue_saved_s"),contribution_pp=100*net/denom))
    require(sum(x["jobs"] for x in results)==len(rows) and
            isclose(sum(x["contribution_pp"] for x in results),100*saved/denom,abs_tol=1e-9),
            "Roles do not reconcile to all-job change")
    return results


def roles(base):
    plan=read_json(base/"freeze.json")
    audit=read_json(base/"audit.json")
    require(audit["freeze_sha256"]==digest(base/"freeze.json") and
            read_json(base/"analysis.json")["audit_sha256"]==digest(base/"audit.json"),"Stale results")
    rows=[]
    for mix in plan["mixes"]:
        for policy in ("reclaim","transfer"):
            if policy not in plan["policies"]:
                continue
            controls=["compact"]
            if "density" in plan["policies"]:
                controls+=["density" if policy=="reclaim" else "reclaim"]
            for control in controls:
                group=[]
                for seed in plan["seeds"]:
                    c=m.Cell(mix,3,6,seed,policy)
                    path=m.folder(base,c)
                    observed=checked(path,audit)
                    ref=checked(m.folder(base,c._replace(policy=control)),audit)
                    require(ref.keys()==observed.keys() and len(ref)==plan["jobs"],"Unpaired jobs")
                    require(digest(path/"bridge.json")==read_json(path/"run.json")["bridge_sha256"],
                            "Stale exchange log")
                    for j,role,gives,takes in classify(observed,read_json(path/"bridge.json")["moves"]):
                        group.append(dict(role=role,gives=gives,takes=takes,control_jct_s=ref[j]["jct_s"],
                                          saved_s=ref[j]["jct_s"]-observed[j]["jct_s"],
                                          queue_saved_s=ref[j]["queue_s"]-observed[j]["queue_s"]))
                rows.extend(summarize(group,stage=plan["stage"],mix=mix,policy=policy,control=control))
    return rows


def report(base):
    shift=[source(m.previous,m.previous.BASE,"task4_0"),source(m,base,"task4_1")]
    combined=roles(base)+roles(base/"stream")
    write_csv(base/"source_shift.csv",shift)
    write_csv(base/"roles.csv",combined)
    write_json(base/"roles.json",dict(post_hoc=True,source_sha256=digest(Path(__file__)),
               role="Ever donor, ever receiver, both or neither on the policy trajectory. "
                    "Conditional on treatment. No single-action causal interpretation.",
               input="Job reference_seconds, mix 30, before scheduling, all eight windows.",
               audit_sha256=[digest(d/"audit.json") for d in (m.previous.BASE,base,base/"stream")],
               output_sha256={k:digest(base/k) for k in ("source_shift.csv","roles.csv")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=m.BASE)
    report(parser.parse_args().base.resolve())
