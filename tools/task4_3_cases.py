"""Attribute paired JCT and wait changes in the two windows affected by donor replacement."""
import argparse
import gzip
from itertools import zip_longest
from pathlib import Path

from task2_8_prepare import read_json,digest,write_json
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
import task4_3_matrix as m


def components(old,new,moves):
    """Partition the outcome by role. Count each job once even across multiple actions."""
    require(old.keys()==new.keys() and old,"Mismatched job lists")
    donors={i["donor"] for i in moves}
    receivers={i["receiver"] for i in moves}
    require(donors|receivers<=old.keys(),"Unknown participant")
    out={}
    for name,group in [("donor",donors-receivers),("receiver",receivers-donors),
                       ("both",donors & receivers),("peers",old.keys()-donors-receivers),("all",old.keys())]:
        out[name+"_jobs"]=len(group)
        for k in ("jct_s","queue_s","start_time_s"):
            out[name+"_"+k+"_added"]=sum(new[j][k]-old[j][k] for j in group)
    return out


def review(base):
    plan=m.verify(base,m.ARENA)
    a=m.audit_of(base)
    independent=read_json(base/"verification.json")
    require(plan["stage"]=="test" and plan["primary"]=="release" and independent["complete"]
            and independent["groups"]["test"]["audit_sha256"]==digest(base/"audit.json"),"Unverified main group")
    table=[]
    for seed in plan["seeds"]:
        paths=[m.folder(base,m.Cell(30,3,6,seed,p)) for p in ("priority","release")]
        for path in paths:
            hashes=a["files"][path.name]
            require(all(digest(path/k)==hashes[k] for k in ("jobs.json","rounds.jsonl.gz","bridge.json")),
                    "Changed physical record")
        old,new=[{j["job"]:j for j in read_json(p/"jobs.json")} for p in paths]
        moves=read_json(paths[1]/"bridge.json")["releases"]
        row=dict(seed=seed,commits=len(moves),**components(old,new,moves))
        with gzip.open(paths[0]/"rounds.jsonl.gz","rb") as x, gzip.open(paths[1]/"rounds.jsonl.gz","rb") as y:
            first=next(((l,r) for l,r in zip_longest(map(loads,x),map(loads,y)) if l!=r),None)
        if not moves:
            require(first is None and old==new,"Non-release trajectory changed")
        else:
            require(len(moves)==1 and first and all(r["round"]==moves[0]["round"] for r in first),
                    "Expected one action and a matching first divergence")
            action=moves[0]
            row.update(kind=action["kind"],round=action["round"],forecast_saved_s=action["saved_s"],
                       offered_width=action["width"])
            for role in ("donor","receiver"):
                key=action[role]
                row[role]=key
                for policy,r in zip(("priority","release"),first,strict=True):
                    found=[j for j in r["running"] if j["job"]==key]
                    row[role+"_"+policy+"_cards"]=sum(n[1] for j in found for n in j["nodes"])
        table.append(row)
    cols=dict.fromkeys(k for r in table for k in r)
    write_csv(base/"release_cases.csv",[cols|r for r in table])
    total=sum(row["all_jct_s_added"] for row in table)
    ref=independent["groups"]["test"]["policies"]
    require(total==ref["release"]["total_jct_s"]-ref["priority"]["total_jct_s"],"Different group total")
    write_json(base/"case_check.json",dict(verification_sha256=digest(base/"verification.json"),
               file_sha256=digest(base/"release_cases.csv"),script_sha256=digest(Path(__file__)),
               total_added_s=total,unchanged_windows=sum(row["commits"]==0 for row in table)))
    print("Verified first divergences and role totals",total,"additional job-seconds")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    review(p.parse_args().base.resolve())
