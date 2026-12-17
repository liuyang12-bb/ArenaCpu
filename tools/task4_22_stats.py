"""Paired eight-window statistics for the six Task 4.22 panels.

--history verifies the 144 controls against frozen inputs. The default mode
adds the 144 new runs and exports pooled and per-window results. --check is
portable and read-only. --check-raw also reloads the original ledgers.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import fmean, median

from task4_4_verify import ci,digest,require
from task4_5_verify import gain,metrics,paired_counts
from task4_14_stats import render
from task4_21_stats import METRICS,PARTS,bootstrap
from task4_22_stats_ledger import (ARMS,OUT,PANELS,PHILLY,extract,file_hash,payload,portable,
                                   seeds,run_name)


MATCHES = (("Joint","S0"),("Joint","Fixed"),("Joint","Arena-Tune"),("Joint","SRTF-Tune"),
           ("Joint","SRTF-Share"),("Arena-Tune","S0"),("SRTF-Tune","SRTF-Share"))
RAW = ("history.json","inputs.csv","controls.csv","jobs.csv.gz","sources.csv")


def compare(a,b):
    left,right = metrics(a),metrics(b)
    result = paired_counts(a,b)
    result.update(equal_clocks=sum(a[k]==b[k] for k in a),
                  all_clocks_equal=int(a==b))
    for k in METRICS:
        x,y = left[k],right[k]
        result["arm_"+k+"_s"] = x
        result["control_"+k+"_s"] = y
        result[k+"_saved_s"] = y-x
        result[k+"_drop_pct"] = gain(x,y)
    require(abs(sum(result[k+"_saved_s"] for k in PARTS)-result["mean_jct_saved_s"])<1e-8,
            "JCT decomposition mismatch")
    return result


def aggregate(key,parts,pooled,dist):
    a,b = key["arm"],key["control"]
    rows = [dict(**key,seed=s,**compare(x,y)) for s,x,y in
            zip(seeds(key["scene"]),parts[a],parts[b],strict=True)]
    merged = dict(**key,windows=len(rows),**compare(pooled[a],pooled[b]))
    values = [r["mean_jct_drop_pct"] for r in rows]
    merged.update(wins=sum(x>0 for x in values),above20=sum(x>20 for x in values),
                  min_pct=min(values),max_pct=max(values),median_pct=median(values),
                  mean_window_pct=fmean(values),p95_worse=sum(r["p95_jct_saved_s"]<0 for r in rows),
                  queue_worse_windows=sum(r["mean_queue_saved_s"]<0 for r in rows))
    intervals = []
    for k in METRICS:
        draws = list(zip(dist[a][k],dist[b][k],strict=True))
        absolute = [y-x for x,y in draws]
        percent = [gain(x,y) for x,y in draws]
        lo,hi = ci(percent)
        merged[k+"_ci025"],merged[k+"_ci975"] = lo,hi
        low_s,high_s = ci(absolute)
        drop = [r[k+"_drop_pct"] for r in rows if r[k+"_drop_pct"] is not None]
        intervals.append(dict(**key,metric=k,arm_s=merged["arm_"+k+"_s"],control_s=merged["control_"+k+"_s"],
                              saved_s=merged[k+"_saved_s"],saved_ci025_s=low_s,saved_ci975_s=high_s,
                              drop_pct=merged[k+"_drop_pct"],ci025=lo,ci975=hi,zero_control_draws=percent.count(None),
                              min_window_pct=min(drop,default=None),max_window_pct=max(drop,default=None),
                              valid_windows=len(drop),wins=sum(x>0 for x in drop)))
    return merged,rows,intervals


def tables(data):
    blocks,starts = portable(data)
    report = defaultdict(list)
    for scene,group in PANELS:
        panel = dict(scene=scene,group=group)
        schedules = (False,True) if scene in PHILLY else (False,)
        main = {}
        for dispatch in schedules:
            parts,pooled,dist = {},{},{}
            for arm in ARMS:
                chunks = []
                for s in seeds(scene):
                    cell = scene,group,s,arm
                    block = blocks[cell]
                    if dispatch:
                        # Translate the decision clock to the end of each
                        # admission bin. All arms see identical front-end delay.
                        adjusted = {}
                        for k,t in block.items():
                            submitted = starts[scene,group,s,k[1]]
                            delay = 300*(max(0,(submitted-301)//300)+2)-submitted
                            require(0<=delay<=300,"Wrong dispatch wait")
                            adjusted[k] = tuple(x+delay for x in t)
                        block = adjusted
                    else:
                        report["runs.csv"].append(dict(**panel,seed=s,arm=arm,run=run_name(cell),
                            jobs=len(block),**{k+"_s":v for k,v in metrics(block).items()}))
                    chunks.append(block)
                parts[arm] = chunks
                pooled[arm] = {k:v for block in chunks for k,v in block.items()}
                dist[arm] = bootstrap(chunks)
                if not dispatch:
                    report["arms.csv"].append(dict(**panel,arm=arm,jobs=len(pooled[arm]),windows=len(chunks),
                        resumed_jobs=sum(q>w for t,q,w in pooled[arm].values()),
                        **{k+"_s":v for k,v in metrics(pooled[arm]).items()}))
            for a,b in MATCHES:
                key = dict(**panel,arm=a,control=b)
                result,individual,intervals = aggregate(key,parts,pooled,dist)
                report["intervals.csv"].extend(dict(timing="submission" if dispatch else "bucket",**r)
                                               for r in intervals)
                if dispatch:
                    old = main[a,b]
                    require(all(abs(result[k+"_saved_s"]-old[k+"_saved_s"])<1e-8
                                for k in METRICS if k.startswith("mean_")),"Dispatch changed paired mean savings")
                    result["mean_admission_s"] = result["arm_mean_jct_s"]-old["arm_mean_jct_s"]
                    for k in METRICS[:3]:
                        result["original_"+k+"_drop_pct"] = old[k+"_drop_pct"]
                    report["dispatch.csv"].append(result)
                    report["dispatch_pairs.csv"].extend(individual)
                    continue
                main[a,b] = result
                report["comparisons.csv"].append(result)
                report["pairs.csv"].extend(individual)
                decomposition = dict(**key,mean_saved_s=result["mean_jct_saved_s"],
                                     queue_saved_s=result["mean_queue_saved_s"])
                for k,s in zip(PARTS,("initial","resume","running"),strict=True):
                    saved = result[k+"_saved_s"]
                    decomposition[s+"_saved_s"] = saved
                    decomposition[s+"_contribution_pp"] = 100*saved/result["control_mean_jct_s"]
                report["decomposition.csv"].append(decomposition)
                report["summary.csv"].append(dict(**key,**{k:result[k] for k in
                    ("control_mean_jct_s","arm_mean_jct_s","mean_jct_drop_pct","mean_jct_ci025","mean_jct_ci975",
                     "wins","above20","min_pct","max_pct","p95_jct_drop_pct","mean_queue_drop_pct")}))
    require(len(report["runs.csv"])==288 and len(report["pairs.csv"])==336
            and len(report["comparisons.csv"])==42 and len(report["dispatch.csv"])==14,"Incomplete estimates")
    return {k:render(v) for k,v in report.items()}


def process(history=False,check=False,check_raw=False):
    verify = check or check_raw
    data = {k:payload(OUT/k) for k in RAW} if check else extract(history)
    if not history:
        data.update(tables(data))
        manifest = dict(stage="task4_22_stats",runs=288,observations=92160,reused=144,new=144,
                        paired_windows=8,jobs_per_window=320,panels=list(PANELS),contrasts=MATCHES,
                        unit="seconds",reduction="100*(control-arm)/control, undefined at zero control",
                        p95="nearest rank over pooled jobs",
                        bootstrap=dict(draws=5000,seed=3301,unit="paired window",interval="percentile 95%",
                                       undefined="percentage bounds blank for any zero denominator"),
                        code={k:digest(Path(__file__).with_name(k+".py")) for k in
                              ("task4_22_stats","task4_22_stats_ledger","task4_21_stats",
                               "task4_14_stats","task4_5_verify","task4_4_verify")},
                        uncompressed_sha256={k:file_hash(data[k]) for k in sorted(data)})
        data["audit.json"] = (json.dumps(manifest,indent=2)+"\n").encode()
    if not verify:
        OUT.mkdir(exist_ok=True,parents=True)
    for k,v in data.items():
        path = OUT/k
        if verify or (path.exists() and k in ("history.json","inputs.csv","controls.csv")):
            require(payload(path)==v,"Artifact drift "+k)
        else:
            path.write_bytes(gzip.compress(v,mtime=0) if k.endswith(".gz") else v)
    if history:
        print("Verified 144 controls, 46080 outcomes, 48 trace windows")
    else:
        print("Verified" if verify else "Exported","288 runs, 92160 outcomes, 42 comparisons")
        print(data["summary.csv"].decode(),end="")
    return data


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--history",action="store_true")
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-raw",action="store_true")
    args = parser.parse_args()
    process(args.history,args.check,args.check_raw)
