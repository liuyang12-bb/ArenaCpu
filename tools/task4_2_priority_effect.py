"""Recompute restart-order effects from paired jobs after the two supplemental audits."""
import argparse
import csv
from math import ceil, isclose
from pathlib import Path

from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task3_3_load import write_csv
import task4_2_matrix as matrix
from task4_2_priority_run import stage
import task4_2_stream_check as check


CASES = (
    ("stream",30,"新长窗  480"),
    ("pressure",30,"4.1 连续  4×320"),
    ("stream_check",30,"4.0 连续  4×320"),
    ("test",30,"新标准  30%"),
    ("test",90,"新标准  90%"),
    ("recheck",30,"旧标准  30%"),
    ("recheck",90,"旧标准  90%"),
)
INPUTS = "job arrive_round model_key requested_gpus template k_samples_per_s input_iter batch".split()


def read_table(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def audit(path):
    a=read_json(path/"audit.json")
    require(a["complete_matrix"] and not a["budget_violations"] and not a["rate_mismatches"]
            and digest(path/"freeze.json")==a["freeze_sha256"],"Unaudited input")
    return a


def load(base,name,mix,seed,arm,extra,main):
    cell=matrix.Cell(mix,3,6,seed,arm)
    if name=="stream_check":
        directory=check.folder(base/name,cell)
        hashes=extra["controls" if arm=="share" else "files"]
    else:
        path=base/"priority" if arm=="priority" else stage(base,name)
        directory=matrix.folder(path,cell)
        hashes=(extra if arm=="priority" else main)["files"]
    for file in ("jobs.json","run.json"):
        require(digest(directory/file)==hashes[directory.name][file],"Changed paired source")
    return read_json(directory/"jobs.json"),read_json(directory/"run.json")["rounds"]


def pack(rows,cutoff):
    packed={}
    for j in rows:
        key=tuple(j[k] for k in INPUTS)
        jct,queue=j["jct_s"],j["queue_s"]
        require(0<=queue<=jct and 0<=j["arrive_round"]<cutoff,"Bad timing")
        packed[key]=(jct,queue,min(jct,(cutoff-j["arrive_round"])*300))
    require(len(packed)==len(rows)==len({j["job"] for j in rows}),"Duplicate jobs")
    return packed


def metrics(samples):
    times=sorted(t for t,q,a in samples)
    count=len(times)
    return dict(mean_jct=sum(times)/count,p95_jct=times[ceil(.95*count)-1],
                mean_queue=sum(q for _,q,_ in samples)/count,submission=sum(a for _,_,a in samples)/count)


def summarize(base,name,mix):
    is_old=name=="stream_check"
    source=base/("stream_check" if is_old else "priority")
    extra=audit(source)
    main=None
    if not is_old:
        parent=stage(base,name)
        require(digest(parent/"audit.json")==extra["references"][name],"Changed reference")
        main=audit(parent)
    def selected(table):
        file=source/(table+".csv")
        require(digest(file)==extra["output_sha256"][file.name],"Unverified table")
        return [r for r in read_table(file)
                if r["stage"]==name and int(r["mix"])==mix and r["policy"]=="priority"]
    refs={r["control"]:r for r in selected("summary")}
    windows=selected("audit")
    totals={arm:[] for arm in ("priority","balance","share")}
    gains=[]
    wins=0
    for window in windows:
        seed=int(window["seed"])
        data={}
        for arm in totals:
            records,cutoff=load(base,name,mix,seed,arm,extra,main)
            data[arm]=pack(records,cutoff)
            if arm!="priority":
                require(limit==cutoff and data[arm].keys()==data["priority"].keys(),"Unpaired inputs")
            limit=cutoff
            totals[arm].extend(data[arm][k] for k in data["priority"])
        local={arm:sum(t[0] for t in values.values()) for arm,values in data.items()}
        gains.append(100*(1-local["priority"]/local["share"]))
        wins+=int(local["priority"]<local["balance"])
    require(len({r["seed"] for r in windows})==len(windows)==int(refs["share"]["windows"])
            and len(totals["priority"])==int(refs["share"]["jobs"]),"Incomplete pairs")
    out=dict(stage=name,mix=mix,windows=len(windows),jobs=len(totals["priority"]),
             wins_vs_balance=wins,over20_vs_share=sum(g>20 for g in gains),
             over25_vs_share=sum(g>25 for g in gains))
    for k in ("priority_batches","priority_changed"):
        out[k]=sum(int(x.get(k) or 0) for x in windows)
    current=metrics(totals["priority"])
    out.update({k+"_s":v for k,v in current.items()})
    for arm in ("share","balance"):
        ref=metrics(totals[arm])
        for k in current:
            if k!="submission":
                require(isclose(current[k],float(refs[arm][k+"_s"])) and
                        isclose(ref[k],float(refs[arm]["control_"+k+"_s"])),"Metric mismatch")
            out[arm+"_"+k+"_s"]=ref[k]
            out[k+"_saved_vs_"+arm+"_s"]=ref[k]-current[k]
            out[k+"_gain_vs_"+arm+"_pct"]=100*(1-current[k]/ref[k]) if ref[k] else None
        out["run_saved_vs_"+arm+"_s"]=out["mean_jct_saved_vs_"+arm+"_s"]-out["mean_queue_saved_vs_"+arm+"_s"]
        out["drain_saved_vs_"+arm+"_s"]=out["mean_jct_saved_vs_"+arm+"_s"]-out["submission_saved_vs_"+arm+"_s"]
        out["slower_vs_"+arm]=sum(a[0]>b[0] for a,b in zip(totals["priority"],totals[arm],strict=True))
    out["balance_gain_vs_share_pct"]=100*(1-out["balance_mean_jct_s"]/out["share_mean_jct_s"])
    return out


def report(base):
    rows=[summarize(base,stage_name,mix) for stage_name,mix,_ in CASES]
    write_csv(base/"priority_effect.csv",rows)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=matrix.BASE)
    rows=report(p.parse_args().base.resolve())
    print("Verified",sum(r["windows"] for r in rows),"pairs in",len(rows),"groups")
