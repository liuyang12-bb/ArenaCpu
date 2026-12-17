"""Task 4.24A. Export 5 workloads x 7 arms x 8 traces, with paired confidence intervals.

Default reads all raw inputs and event logs. --check uses only the published
ledger. --check-raw verifies the export against all original source files.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from task4_4_verify import ci,digest,require
from task4_5_verify import metrics
from task4_14_stats import render
from task4_21_stats import SAMPLES,bootstrap
from task4_22_stats import aggregate
from task4_24a_ledger import (BASE,ARMS,SCENES,COUNTS,extract,portable,seeds,load,payload,file_hash)


RATIOS = dict(gpu_occupancy=("gpu_rounds","available_gpu_rounds"),
              host_limited_jobs=("host_limited","job_rounds"),
              input_binding_jobs=("input_binding_actual","job_rounds"),
              host_limited_gpus=("host_limited_gpu_rounds","gpu_rounds"),
              input_binding_gpus=("input_binding_gpu_rounds","gpu_rounds"),
              fallback_gpus=("fallback_gpu_rounds","gpu_rounds"))


def counters(source):
    c = {k:int(source[k]) for k in COUNTS}
    c["available_gpu_rounds"] = 128*c["rounds"]
    return c


def fractions(x):
    return {k+"_pct":100*x[a]/x[b] for k,(a,b) in RATIOS.items()}


def pooled_resources(parts):
    total = {k:sum(p[k] for p in parts) for k in parts[0]}
    values = fractions(total)
    for k,(a,b) in RATIOS.items():
        dist = [100*sum(parts[i][a] for i in draw)/sum(parts[i][b] for i in draw) for draw in SAMPLES]
        values[k+"_ci025"],values[k+"_ci975"] = ci(dist)
    return total|values


def tables(data):
    sources,blocks = portable(data)
    report = defaultdict(list)
    for idx,scene in enumerate(SCENES,1):
        key = dict(workload=f"W{idx}",scene=scene,group="B")
        parts,pooled,dist = {},{},{}
        for arm in ARMS:
            parts[arm] = []
            usage = []
            for s in seeds(scene):
                c = scene,"B",s,arm
                block = blocks[c]
                resource = counters(sources[c])
                parts[arm].append(block)
                usage.append(resource)
                report["runs.csv"].append(dict(**key,seed=s,arm=arm,jobs=len(block),
                    **{k+"_s":v for k,v in metrics(block).items()},**resource,**fractions(resource)))
            pooled[arm] = {k:t for p in parts[arm] for k,t in p.items()}
            dist[arm] = bootstrap(parts[arm])
            row = dict(**key,arm=arm,windows=len(parts[arm]),jobs=len(pooled[arm]))
            for k,v in metrics(pooled[arm]).items():
                row[k+"_s"] = v
                row[k+"_ci025_s"],row[k+"_ci975_s"] = ci(dist[arm][k])
            row.update(pooled_resources(usage))
            report["arms.csv"].append(row)
        for control in ARMS[:-1]:
            pair = dict(**key,arm="Joint",control=control)
            result,rows,intervals = aggregate(pair,parts,pooled,dist)
            report["pairs.csv"].extend(rows)
            report["comparisons.csv"].append(result)
            report["intervals.csv"].extend(intervals)
            summary = dict(**pair,windows=result["windows"],wins=result["wins"],jobs=result["jobs"])
            for k in ("mean_jct","p95_jct","mean_queue","mean_initial_wait"):
                for field in ("control_"+k+"_s","arm_"+k+"_s",k+"_drop_pct",k+"_ci025",k+"_ci975"):
                    summary[field] = result[field]
            report["summary.csv"].append(summary)
    require(len(report["pairs.csv"])==240 and len(report["runs.csv"])==280
            and len(report["arms.csv"])==35 and len(report["summary.csv"])==30,"Incomplete comparisons")
    return {k:render(v) for k,v in report.items()}


def process(check=False,check_raw=False):
    readonly = check or check_raw
    data = ({k:payload(BASE/k) for k in ("jobs.csv.gz","sources.csv")} if check else extract())
    publish(data,readonly)


def publish(data,readonly):
    """Complete a fresh raw ledger or compare every table in an existing release."""
    data.update(tables(data))
    modules = ("task4_24a","task4_24a_run","task4_24a_ledger","task4_22_stats","task4_22_stats_ledger",
               "task4_21_stats","task4_14_stats","task4_4_verify","task4_5_verify")
    audit = dict(stage="task4_24a",protocol_sha256=digest(BASE/"protocol.json"),verified=True,
                 panels=SCENES,arms=ARMS,runs=280,reused=248,new=32,jobs=89600,jobs_per_run=320,
                 windows_per_scene=8,units="seconds",endpoint="pooled JCT mean and nearest-rank P95",
                 reduction="100*(control-Joint)/control, undefined for zero denominator",
                 bootstrap=dict(unit="paired trace",draws=5000,seed=3301,interval="95% percentile"),
                 resource_rates=RATIOS,clock="300 s admission clock, exclude terminal empty record",
                 code={k:digest(Path(__file__).with_name(k+".py")) for k in modules},
                 uncompressed_sha256={k:file_hash(data[k]) for k in sorted(data)})
    data["audit.json"] = (json.dumps(audit,indent=2)+"\n").encode()
    for name,blob in data.items():
        if readonly:
            require(payload(BASE/name)==blob,"Artifact drift "+name)
        else:
            (BASE/name).write_bytes(gzip.compress(blob,mtime=0) if name.endswith(".gz") else blob)
    print("Verified" if readonly else "Exported","280 runs, 89600 jobs, 30 paired comparisons")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-raw",action="store_true")
    process(**vars(p.parse_args()))
