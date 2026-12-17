"""Task 4.21 source adapters and independent portable ledger checks.

The two clock variants are paired transformations of the same jobs. B and D
refer to GPU scalar eligibility. Neither the clock nor the eligibility group
creates a new independent source window.
"""
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
from math import isfinite

from task4_4_verify import digest, require
from task4_5_verify import clocks, metrics
from task4_14_stats import INPUTS, OUTCOMES, JOBS, job_fields, load, render, rows, signature


RESULTS = Path(__file__).resolve().parents[1]/"results"
PARENT = RESULTS/"task4_20"
OUT = RESULTS/"task4_21_stats"
SEEDS = tuple(range(58001,58009))
FAMILIES = ("raw","norm")
DIRECT = ("S0","Fixed","Joint")
ARMS = {"B":(*DIRECT,"Gavel-TP","Sia-MIP","AFS-L","AFS-Host"), "D":DIRECT}
PERIOD = 300
EXTRAS = ("submission_time_s","duration_s","admission_wait_s","running_rounds",
          "gpu_rounds","fallback_gpu_rounds")


def cells():
    for family in FAMILIES:
        for group,arms in ARMS.items():
            for seed in SEEDS:
                for arm in arms:
                    yield family,group,seed,arm


def adapter(family,group,seed,arm):
    """Locate 32 existing B controls, 80 new B baselines and 48 D replays."""
    old = group=="B" and arm in ("S0","Joint")
    source = PARENT if old else RESULTS/("task4_21a" if group=="B" else "task4_21b")
    scene = family+("1" if old else "250")
    return source, f"{scene}_{group}_{seed}_{arm}"


def charge_coverage(path,jobs):
    """Count card-rounds using actual widths, not requested widths or wall time."""
    evidence = Counter()
    execution = defaultdict(Counter)
    with gzip.open(path/"rounds.jsonl.gz","rb") as stream:
        for tick,line in enumerate(stream):
            row = json.loads(line)
            require(row["round"] == tick and row["interval_start_s"] == PERIOD*(tick+1),path.name)
            used = 0
            for job in row["running"]:
                stat = execution[job["job"]]
                n = sum(w for _,w,_,_ in job["nodes"])
                require(n in (1,2,4,8,16) and stat.get("last") != tick,"Bad running entry "+path.name)
                stat.setdefault("first",tick)
                stat["last"] = tick
                stat["running_rounds"] += 1
                stat["gpu_rounds"] += n
                stat["fallback_gpu_rounds"] += n*(job["evidence"]=="native_fallback")
                evidence[job["evidence"]] += n
                used += n
            require(used <= 128, "GPU overspend "+path.name)
    require(evidence.keys() <= {"exact","native_fallback"} and execution.keys()==set(JOBS),
            "Unknown evidence or job "+path.name)
    for job in jobs:
        stat = execution[job["job"]]
        t,q,_ = clocks(job)
        require(job["start_time_s"] == PERIOD*(stat["first"]+1)
                and job["completion_time_s"] == PERIOD*(stat["last"]+2)
                and t-q == PERIOD*stat["running_rounds"], "Execution clock "+path.name)
    return execution


def read_cell(cell, trace):
    """Check a completed run and its independent receipt before reading outcomes."""
    family,group,seed,arm = cell
    source,name = adapter(*cell)
    path = source/"runs"/name
    marker = path/"complete.json"
    file = source/"checks"/(name+".json")
    receipt,done,m = load(file),load(marker),load(path/"run.json")
    files,stats = done["files"],receipt["stats"]
    require({"run.json","jobs.json","rounds.jsonl.gz"} <= files.keys()
            == {f.name for f in path.iterdir() if f.is_file() and f!=marker}
            and all(digest(path/k)==v for k,v in files.items()), "Changed files "+name)
    stamp = digest(source/"protocol.json")
    require(done["protocol_sha256"]==stamp and m["arm"]==arm and m["group"]==group
            and m["seed"]==seed and m["scene"]==name.split("_")[0]
            and m["trace_sha256"]==digest(trace) and m["loader_per_gpu"]==.25, "Metadata drift "+name)
    tag = receipt.get("tag",receipt)
    require(tag["marker"]==digest(marker) and tag["protocol"]==stamp,"Stale receipt "+name)
    jobs = sorted(load(path/"jobs.json"), key=lambda r:r["job"])
    require([r["job"] for r in jobs]==JOBS,"Invalid jobs "+name)
    execution = charge_coverage(path,jobs)
    require(sum(t["gpu_rounds"] for t in execution.values())==stats["slot_gpu_rounds"]
            and sum(t["fallback_gpu_rounds"] for t in execution.values())==stats["fallback_gpu_rounds"],
            "GPU-round evidence mismatch "+name)
    key = dict(run=name,source=source.name,clock=family,group=group,seed=seed,arm=arm)
    info = dict(**key,protocol_sha256=stamp,complete_sha256=digest(marker),check_sha256=digest(file),
                trace_sha256=m["trace_sha256"],inputs=signature(jobs))
    data = []
    for job,row in zip(jobs,rows(trace),strict=True):
        start = int(row["submission_time"])
        delay = PERIOD*(2+job["arrive_round"])-start
        require(int(row["num_iteration"])==5*job["input_iter"] and int(row["num_gpu"])==job["requested_gpus"]
                and int(row["batch_size"])==job["batch"] and row["gpu_type"]==job["reference_device_key"].split("_")[1]
                and row["model_name"].replace("__","_")+"_"+row["batch_size"]==job["model_key"],name)
        item = {k:job[k] for k in (*INPUTS,*OUTCOMES)}
        stat = execution[job["job"]]
        data.append(dict(**key,**item,submission_time_s=start,duration_s=int(row["deadline"])-start,
                         admission_wait_s=delay,**{k:stat[k] for k in EXTRAS[3:]}))
    return info,data


def extract():
    runs,jobs = [],[]
    parents = (PARENT,RESULTS/"task4_21a",RESULTS/"task4_21b")
    stamps = {p:digest(p/"audit.json") for p in parents}
    audits = {p:load(p/"audit.json") for p in parents}
    require(all(audits[p]["protocol"]==digest(p/"protocol.json") and audits[p]["runs"]==n
                for p,n in zip(parents,(288,112,48),strict=True)), "Unexpected source panel")
    for cell in cells():
        family,group,seed,arm = cell
        trace = PARENT/"inputs"/(family+"250")/"holdout/inputs"/f"m30_l3_s{seed}"/"simulate_trace_philly.csv"
        info,entries = read_cell(cell,trace)
        source = RESULTS/info["source"]
        require(audits[source]["checks"][info["run"]]==info["check_sha256"],"Changed receipt "+info["run"])
        if source==PARENT:
            name = f"{family}250_{group}_{seed}_{arm}"
            path = parents[1]/"checks"/(name+".json")
            ref = load(path)
            require(audits[parents[1]]["checks"][name]==digest(path) and ref["reused"]
                    and ref["inputs"]==info["inputs"] and ref["marker"]==info["complete_sha256"],
                    "Reused controls disagree "+name)
        info["source_audit_sha256"] = stamps[source]
        runs.append(info)
        jobs.extend(entries)
    require(all(digest(p/"audit.json")==stamps[p] for p in parents),"Source changed during export")
    return render(runs),render(jobs)


def decode(payload):
    return csv.DictReader(io.StringIO(payload.decode("utf8")),strict=True)


def ledger(source_bytes,job_bytes):
    """Portable path. Recompute times, input signatures and coverage without raw runs."""
    records = defaultdict(list)
    for r in decode(job_bytes):
        key = (r["clock"],r["group"],int(r["seed"]),r["arm"])
        src,name = adapter(*key)
        require(r["source"]==src.name and r["run"]==name,"Job source mismatch")
        records[key].append(job_fields(r)|{k:int(r[k]) for k in EXTRAS})
    index = {}
    for r in decode(source_bytes):
        key = (r["clock"],r["group"],int(r["seed"]),r["arm"])
        src,name = adapter(*key)
        require(key not in index and r["source"]==src.name and r["run"]==name
                and all(len(r[k])==64 and int(r[k],16)>=0 for k in r if k.endswith("_sha256")),
                "Run source mismatch")
        index[key] = r
    require(index.keys()==records.keys()==set(cells()),"Incomplete comparison matrix")
    inputs, traces, paired = {},{},{}
    runs,blocks,waits = [],{},{}
    for cell in cells():
        family,group,seed,arm = cell
        js,info = records[cell],index[cell]
        require([j["job"] for j in js]==JOBS and signature(js)==info["inputs"],info["run"])
        sample = family,seed
        require(inputs.setdefault(sample,info["inputs"])==info["inputs"]
                and traces.setdefault(sample,info["trace_sha256"])==info["trace_sha256"],
                "Unpaired B or D inputs "+info["run"])
        sample_waits = waits.setdefault(sample,{})
        block = blocks[cell] = {}
        for j in js:
            name = j["job"]
            t,q,w = clocks(j)
            submit = j["submission_time_s"]
            tick = max(0,(submit-PERIOD-1)//PERIOD)
            delay = (tick+2)*PERIOD-submit
            require(j["reference_source"]=="requested_official_exact" and j["input_iter"]>0
                    and all(isfinite(j[k]) and j[k]>0 for k in ("reference_seconds","k_samples_per_s"))
                    and j["duration_s"]>0 and tick==j["arrive_round"] and 0<=delay<=PERIOD
                    and delay==j["admission_wait_s"]==sample_waits.setdefault(name,delay)
                    and j["changes"]>=1 and t-q==j["running_rounds"]*PERIOD
                    and 0<=j["fallback_gpu_rounds"]<=j["gpu_rounds"]
                    and j["running_rounds"]<=j["gpu_rounds"]<=16*j["running_rounds"]
                    and (group=="B" or not j["fallback_gpu_rounds"]), f"Invalid {cell}/{name}")
            common = tuple(j[k] for k in (*INPUTS,"duration_s") if k!="arrive_round")
            require(paired.setdefault((seed,name),common)==common,"Clock-only pairing failed")
            block[seed,name] = t,q,w
        gpu = sum(j["gpu_rounds"] for j in js)
        fallback = sum(j["fallback_gpu_rounds"] for j in js)
        runs.append(dict(family=family,group=group,seed=seed,arm=arm,run=info["run"],jobs=len(js),
                         slot_gpu_rounds=gpu,fallback_gpu_rounds=fallback,fallback_gpu_pct=100*fallback/gpu,
                         resumed_jobs=sum(q>w for t,q,w in block.values()),
                         **{k+"_s":v for k,v in metrics(block).items()}))
    checks = [dict(family=f,seed=s,paired_runs=sum(map(len,ARMS.values())),jobs=len(JOBS),
                   same_inputs_B_D=True,clock_only_change=True,inputs=inputs[f,s],trace_sha256=traces[f,s],
                   mean_admission_s=sum(waits[f,s].values())/len(JOBS)) for f in FAMILIES for s in SEEDS]
    return blocks,waits,records,{"runs.csv":runs,"inputs.csv":checks}
