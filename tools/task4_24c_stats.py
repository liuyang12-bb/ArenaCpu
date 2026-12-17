"""Task 4.24C window-paired estimates. --check needs only portable ledgers and statistics."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import io
import json

from task4_4_verify import require, ci, digest, draws
from task4_5_verify import metrics, clocks
from task4_14_stats import job_fields, signature, render
from task4_21_stats import bootstrap, SAMPLES
from task4_22_stats import aggregate
from task4_24a import pooled_resources, counters

BASE=Path(__file__).resolve().parents[1]/"results/task4_24c"
ORDER=("Joint","GQHA","GQCA","Fixed","GHCA","QCA","GQ")
SWITCHES=dict(zip(ORDER,("GQHCA","GQHA","GQCA","GQHC","GHCA","QCA","GQ"),strict=True))
MATCHES=(("C","Joint","GQHA"),("H","Joint","GQCA"),("A","Joint","Fixed"),("Q","Joint","GHCA"),
         ("G+H","Joint","QCA"),("H+C+A","Joint","GQ"),("G|H=0","GQCA","QCA"))
SEEDS=tuple(range(53101,53109))
SCENES={"W1":"w90-quad-250","W2":"w90-quad-125","W3":"w60-normal-250"}
TOTAL=("mean_jct","p95_jct","mean_queue","mean_initial_wait","mean_run")
SOURCES=("protocol.json","audit.json","runs.csv","jobs.csv.gz","resources.csv")
MODULES=("task4_24c_stats","task4_24c_resources","task4_24a","task4_24a_ledger","task4_22_stats",
         "task4_22_stats_ledger","task4_21_stats","task4_14_stats","task4_4_verify","task4_5_verify")


def csv_table(path):
    raw=path.read_bytes()
    if path.suffix==".gz":
        raw=gzip.decompress(raw)
    return csv.DictReader(io.StringIO(raw.decode("utf-8"),newline=""),strict=True)


def validate():
    p=json.loads((BASE/"protocol.json").read_bytes())
    d=json.loads((BASE/"audit.json").read_bytes())
    require(d["verified"] and d["protocol"]==digest(BASE/"protocol.json") and d["new"]==64 and d["reused"]==104
            and p["arms"]==SWITCHES and p["scenes"]==SCENES and tuple(p["seeds"])==SEEDS and
            p["group"]=="B" and p["bootstrap"]["draws"]==len(SAMPLES)==5000
            and p["bootstrap"]["seed"]==3301 and SAMPLES==draws(8),"Wrong protocol")
    for name,stamp in d["uncompressed_sha256"].items():
        raw=(BASE/name).read_bytes()
        require(sha256(gzip.decompress(raw) if name.endswith(".gz") else raw).hexdigest()==stamp,name)
    expected={f"{sc}_B_{seed}_{arm}" for sc in SCENES.values() for seed in SEEDS for arm in ORDER}
    source={row["run"]:row for row in csv_table(BASE/"runs.csv")}
    resources={row["run"]:row for row in csv_table(BASE/"resources.csv")}
    require(source.keys()==resources.keys()==expected,"Incomplete sources")
    jobs=defaultdict(list)
    for row in csv_table(BASE/"jobs.csv.gz"):
        name=row["run"]
        require(name in source and all(source[name][k]==row[k] for k in
            ("workload","scene","group","arm","seed","switches")),"Wrong job metadata")
        jobs[name].append(job_fields(row))
    require(jobs.keys()==expected,"Job set")
    fingerprints={}
    data={}
    for name,info in source.items():
        rows=jobs[name]
        w,sc,s,a=info["workload"],info["scene"],int(info["seed"]),info["arm"]
        ref=resources[name]
        require(name==f"{sc}_B_{s}_{a}" and SCENES[w]==sc and info["group"]=="B"
                and info["switches"]==SWITCHES[a] and len(rows)==320
                and [r["job"] for r in rows]==[f"job_{i:03d}" for i in range(1,321)]
                and all(info[k]==ref[k] for k in ("workload","scene","seed","arm","complete_sha256"))
                and signature(rows)==info["inputs"]==fingerprints.setdefault((w,s),info["inputs"]),
                "Unpaired data "+name)
        block={(s,j["job"]):clocks(j) for j in rows}
        used=counters(ref)
        r=metrics(block)
        require(all(float(info[k+"_s"])==v for k,v in r.items()) and
                all(q==first for _,q,first in block.values()) and
                sum(t-q for t,q,_ in block.values())==used["job_rounds"]*300
                and used["available_gpu_rounds"]==int(info["capacity_gpu_rounds"])==
                    128*(max(j["completion_time_s"] for j in rows)//300-1)
                and used["gpu_rounds"]==int(info["slot_gpu_rounds"])
                and used["fallback_gpu_rounds"]==int(info["fallback_gpu_rounds"])
                and 0<=used["input_binding_actual"]==int(info["input_binding_actual"])<=used["host_limited"]<=used["job_rounds"]
                and 0<=used["input_binding_gpu_rounds"]<=used["host_limited_gpu_rounds"]<=used["gpu_rounds"]<=used["available_gpu_rounds"],
                "Resource or timing mismatch "+name)
        data[w,a,s]=block,used,info
    require(all(fingerprints["W1",s]==fingerprints["W2",s] for s in SEEDS),"Unpaired beta windows")
    return data


def tables(data):
    out=defaultdict(list)
    for w,scene in SCENES.items():
        key=dict(workload=w,scene=scene,group="B")
        parts,pooled,dist={},{},{}
        for a in ORDER:
            blocks,usage,info=zip(*(data[w,a,s] for s in SEEDS),strict=True)
            parts[a]=blocks
            pooled[a]={k:v for part in blocks for k,v in part.items()}
            dist[a]=bootstrap(blocks)
            counts=pooled_resources(usage)
            line=dict(**key,arm=a,switches=SWITCHES[a],windows=8,jobs=len(pooled[a]),**counts)
            for k,v in metrics(pooled[a]).items():
                line[k+"_s"]=v
                line[k+"_ci025_s"],line[k+"_ci975_s"]=ci(dist[a][k])
            for k in ("nondefault_decisions","multi_decisions","nondefault_jobs","active_contracts",
                      "native_guard_skips","slot_reconfigs","slot_reconfig_s"):
                line[k]=sum(int(i[k]) for i in info)
            out["arms.csv"].append(line)
        for contrast,a,b in MATCHES:
            name=dict(**key,contrast=contrast,arm=a,control=b)
            result,individual,intervals=aggregate(name,parts,pooled,dist)
            out["pairs.csv"].extend(individual)
            out["intervals.csv"].extend(intervals)
            out["comparisons.csv"].append(result)
            row=dict(**name,windows=8,wins=result["wins"],jobs=len(pooled[a]))
            for k in TOTAL:
                for field in ("control_"+k+"_s","arm_"+k+"_s",k+"_saved_s",k+"_drop_pct",k+"_ci025",k+"_ci975"):
                    row[field]=result[field]
            row["control_mean_jct_increase_pct"]=100*result["mean_jct_saved_s"]/result["arm_mean_jct_s"]
            out["summary.csv"].append(row)
    require(len(out["pairs.csv"])==168 and len(out["summary.csv"])==len(out["arms.csv"])==21,"Coverage")
    return {k:render(rows) for k,rows in out.items()}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    contents=tables(validate())
    cert=dict(verified=True,protocol=digest(BASE/"protocol.json"),sources={k:digest(BASE/k) for k in SOURCES},
              code={k:digest(Path(__file__).with_name(k+".py")) for k in MODULES},
              tables={k:sha256(data).hexdigest() for k,data in contents.items()})
    contents["stats.json"]=(json.dumps(cert,indent=2,allow_nan=False)+"\n").encode()
    for k,raw in contents.items():
        if a.check:
            require((BASE/k).read_bytes()==raw,k)
        else:
            (BASE/k).write_bytes(raw)
    print("Verified 168 replays, 53,760 jobs, 21 comparisons, 5,000 paired draws.")


if __name__=="__main__":
    main()
