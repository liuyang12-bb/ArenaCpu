"""Post-hoc check: predict held-out PP supply and PP-vs-DP ranking using only DP loader clocks."""
import argparse
from collections import defaultdict
from statistics import mean, median
import json
from pathlib import Path
from task4_8d_analysis import digest, series, render, BASE, ANCHORS, check, gpu_rates
from task4_8c_model import ceiling


def calibrate(record):
    """Per-core physical production rate, including concurrent ranks sharing one logical CPU."""
    by_cpu=defaultdict(list)
    for rank in record["rank_data"]:
        by_cpu[rank["affinity"][0]].append(rank)
    n=record["n"]
    check(record["case"][-1]=="dp" and sum(x["reads"] for v in by_cpu.values() for x in v)==n,"dp only")
    return tuple(1e9*sum(x["reads"] for x in pool)/(max(x["end"] for x in pool)-record["start"])
                 for _,pool in sorted(by_cpu.items()))


def load(shape,path,cores):
    # Logical work per active CPU, fixed by the declared assignment, not test timings.
    if shape=="pair" and cores==1:
        return (2.,) if path=="full" else (1.,)
    if path in ("dp","spread"):
        return (.5,.5)
    return (1.,1.) if path=="full" else (1.,0.)


def calculate(base):
    data=base/"measure"
    check(len(list(series(data)))==75,"input count")
    records=[json.loads(s) for s in (data/"trials.jsonl").read_bytes().splitlines()]
    rates={k:gpu_rates(k) for k in ANCHORS}
    groups=defaultdict(dict)
    for t in records:
        b,p,s,c,z,path=t["case"]
        groups[s,p,c,z][b,path]=t
    for (s,p,c,z),g in sorted(groups.items()):
        _,_,pp,dp,_=ANCHORS[s]
        for (b,path),t in sorted(g.items()):
            if path=="dp":
                continue
            training=[i for i in [1,2,3] if i!=b]
            cap=tuple(median(v) for v in zip(*(calibrate(g[i,"dp"]) for i in training),strict=True))
            hp=ceiling(cap,load(s,path,c))
            hd=ceiling(cap,load(s,"dp",c))
            actual=t["rate"]
            baseline=g[b,"dp"]["rate"]
            row=dict(shape=s,pipe=p,cores=c,peers=z,block=b,path=path,fit_blocks="|".join(map(str,training)),
                     service="|".join(map(str,cap)),pp_pred=hp,dp_pred=hd,pp_observed=actual,dp_observed=baseline,
                     pp_ape=abs(hp/actual-1)*100,dp_ape=abs(hd/baseline-1)*100,
                     ignores_route_ape=abs(hd/actual-1)*100,
                     pred_flip="",actual_flip="",correct="")
            if path!="spread":
                def flip(h1,h2):
                    return int(min(h1,rates[s][pp])<min(h2,rates[s][dp]))
                pred=flip(hp,hd)
                ref=flip(actual,baseline)
                row.update(pred_flip=pred,actual_flip=ref,correct=int(pred==ref))
            yield row


def main(base,verify):
    rows=list(calculate(base))
    check(len(rows)==48,"all PP comparisons")
    sets={"ranked":[r for r in rows if r["path"]!="spread"],
          "pair":[r for r in rows if r["shape"]=="pair"],
          "quad_center":[r for r in rows if r["shape"]=="quad" and r["path"]=="label"],
          "text":[r for r in rows if r["shape"]=="text"],
          "spread_idle":[r for r in rows if r["path"]=="spread" and r["peers"]==0],
          "spread_competing":[r for r in rows if r["path"]=="spread" and r["peers"]>0]}
    out={}
    for key,items in sets.items():
        v=dict(n=len(items),mape=mean(r["pp_ape"] for r in items),
               naive=mean(r["ignores_route_ape"] for r in items))
        if items[0]["correct"]!="":
            v.update(correct=sum(r["correct"] for r in items),predicted=sum(r["pred_flip"] for r in items),
                     observed=sum(r["actual_flip"] for r in items),
                     missed=sum(r["pred_flip"]<r["actual_flip"] for r in items),
                     extra=sum(r["pred_flip"]>r["actual_flip"] for r in items))
        elif key=="spread_competing":
            # Exploratory after observing the error. Per core, two active DP
            # readers become one active first-stage reader. No stored prediction
            # or ranking is replaced by this equal-timeslice approximation.
            def ratio(peers):
                return (1/(1+peers))/(2/(2+peers))
            v["posthoc_equal_share_ape"]=[100*abs(r["pp_pred"]*ratio(r["peers"])/r["pp_observed"]-1)
                                          for r in items]
            v["posthoc_equal_share_mape"]=mean(v["posthoc_equal_share_ape"])
        print(key,v)
        out[key]=v
    out["all_48_mape"]=mean(r["pp_ape"] for r in rows)
    out["script"]=digest(Path(__file__))
    out["model"]=digest(Path(__file__).with_name("task4_8c_model.py"))
    out["raw"]=digest(base/"measure"/"trials.jsonl")
    dest=base/"analysis"
    for f,content in [(dest/"transfer.csv",render(rows)),(dest/"transfer.json",
                         (json.dumps(out,indent=2,allow_nan=False)+"\n").encode())]:
        if verify:
            check(f.read_bytes()==content,"transfer mismatch")
        else:
            f.write_bytes(content)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    main(args.base,args.check)
