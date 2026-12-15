"""Post hoc job-level exposure diagnostics. Do not use outcome strata as independent tests."""
import argparse
from collections import Counter, defaultdict
import gzip
from pathlib import Path
from statistics import mean

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_9_matrix import BASE, Cell, folder


def profile(path, audit):
    for k,v in audit['files'][path.name].items():
        require(v==digest(path/k),"Changed raw input")
    run=load_run(path)
    slots=path/"slots.jsonl.gz"
    stats=Counter()
    if "slots_sha256" in run.manifest:
        require(digest(slots)==run.manifest["slots_sha256"],"Changed slot log")
    with gzip.open(slots,"rb") as f:
        for event in map(loads,f):
            for phase in event["phases"]:
                if phase["name"]=="_running_jobs_upgrade_trial":
                    n=phase["counts"].get("commits",0)
                    stats["upgrade_passes"]+=1
                    stats["ten_steps"]+=n==10
                    stats["zero_steps"]+=n==0
    counts=defaultdict(Counter)
    with gzip.open(path/"rounds.jsonl.gz","rb") as f:
        for row in map(loads,f):
            for e in row["running"]:
                n=sum(x[1] for x in e["nodes"])
                x=counts[e["job"]]
                x["rounds"]+=1
                x["gpu_rounds"]+=n
                x["a100_rounds"]+=e["gpu"]=="a100"
                x["fallback_rounds"]+=e["evidence"]=="native_fallback"
                x["max_cards"]=max(x["max_cards"],n)
                x["charge_s"]+=min(40,n*10)*e["changed"]
    result={}
    for j,rec in run.jobs.items():
        x=counts[j]
        require(rec["jct_s"]-rec["queue_s"]==300*x["rounds"],"Exposure mismatch")
        result[j]=dict(jct_s=rec["jct_s"],queue_s=rec["queue_s"],avg_cards=x["gpu_rounds"]/x["rounds"],**x)
    return run.jobs,result,stats


def breakdown(rows):
    return dict(jobs=len(rows),slower_10=sum(r["harm"] for r in rows),
                slower_50=sum(2*r["native_jct_s"]>3*r["share_jct_s"] for r in rows),
                slower_100=sum(r["native_jct_s"]>2*r["share_jct_s"] for r in rows),
                fewer_mean_cards=sum(r["native_avg_cards"]<r["share_avg_cards"] for r in rows),
                no_extra_wait=sum(r["native_queue_s"]<=r["share_queue_s"] for r in rows),
                any_fallback=sum(r["native_fallback_rounds"]+r["share_fallback_rounds"]>0 for r in rows),
                avg_charge_delta_s=mean(r["native_charge_s"]-r["share_charge_s"] for r in rows),
                avg_jct_delta_s=mean(r["native_jct_s"]-r["share_jct_s"] for r in rows))


def expose(base):
    audit=read_json(base/"audit.json")
    analysis=read_json(base/"analysis.json")
    require(analysis["audit_sha256"]==digest(base/"audit.json"),"Stale analysis")
    rows=[]
    passes=defaultdict(Counter)
    for seed in analysis["seeds"]:
        inputs={}
        for policy in ("share","native"):
            path=folder(base,Cell(90,3,6,seed,policy))
            jobs,inputs[policy],stats=profile(path,audit)
            passes[policy].update(stats)
        for uid,job in sorted(jobs.items()):
            pair={arm+"_"+k:v for arm,group in inputs.items() for k,v in group[uid].items()}
            harm=10*pair["native_jct_s"]>11*pair["share_jct_s"]
            rows.append(dict(seed=seed,job=uid,family=job["family"],requested=job["requested_gpus"],
                             sensitivity=job["template"],harm=harm,**pair))
    affected=[i for i in rows if i["harm"]]
    require(len(affected)==analysis["primary"]["slower_over_10pct"],"Harm mismatch")
    exact=[i for i in rows if not i["native_fallback_rounds"]+i["share_fallback_rounds"]]
    result=dict(analysis_sha256=digest(base/"analysis.json"),code=digest(Path(__file__)),
                notes="90% Native vs Share. harm = JCT > 1.1 times Share. Descriptive, conditioned on actual placements.",
                upgrade=passes,all=breakdown(rows),affected=breakdown(affected),both_exact=breakdown(exact),
                moe_affected=breakdown([i for i in affected if i["family"]=="moe"]))
    write_csv(base/"exposure.csv",rows)
    result["csv_sha256"]=digest(base/"exposure.csv")
    write_json(base/"exposure.json",result)
    print(base.name,result["upgrade"],result["affected"],result["both_exact"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    expose(p.parse_args().base)
