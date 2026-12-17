"""Reconcile the seven policies with signed ledgers and the raw 300 s service logs."""
from collections import defaultdict
import gzip
import json
from math import isclose

from task4_4_verify import digest,require
from task4_5_verify import clocks
from task4_14_stats import INPUTS,OUTCOMES,job_fields,signature,load,render
from task4_22_stats_ledger import (RESULTS,ORACLE,PHILLY,expected,seeds,seed_key,check_jobs,
                                   file_hash,payload,decode,run_name)


BASE = RESULTS/"task4_24a"
SCENES = ("w90-quad-250","w90-quad-125","w60-normal-250","raw250","norm250")
ARMS = ("S0","SRTF-Tune","Sia-MIP","Gavel-TP","AFS-L","AFS-Host","Joint")
COUNTS = ("rounds","job_rounds","gpu_rounds","fallback_gpu_rounds","host_limited",
          "input_binding_actual","host_limited_gpu_rounds","input_binding_gpu_rounds")


def cells():
    for scene in SCENES:
        for s in seeds(scene):
            for a in ARMS:
                yield scene,"B",s,a


def origin(cell):
    scene,_,s,a = cell
    if a=="SRTF-Tune":
        return "task4_22_stats","task4_22"
    if a in ("S0","Joint"):
        if scene in PHILLY:
            return "task4_22_stats","task4_20"
        return "task4_22_stats",("task4_21c" if scene==SCENES[0] else "task4_13/confirm/"+scene)
    if scene in PHILLY:
        return "task4_21_stats","task4_21a"
    return ("task4_14","task4_14") if scene!=SCENES[0] else ("new","task4_24a")


def history():
    sources,archive = {},defaultdict(list)
    prev = {c:origin(c)[0] for c in cells() if origin(c)[0]!="new"}
    for stage in sorted(set(prev.values())):
        base = RESULTS/stage
        proof = load(base/"audit.json")
        old = digest(base/"audit.json")
        for name in ("runs.csv" if stage=="task4_14" else "sources.csv","jobs.csv.gz"):
            data = payload(base/name)
            require(file_hash(data)==proof["uncompressed_sha256"][name],"Changed historical "+stage+"/"+name)
            for r in decode(data):
                c = seed_key(r)
                if prev.get(c)!=stage:
                    continue
                if name=="jobs.csv.gz":
                    archive[c].append(job_fields(r))
                else:
                    require(c not in sources,c)
                    sources[c] = dict(audit_sha256=old,complete_sha256=r["complete_sha256"],
                                      inputs=r["inputs"],run=r.get("source_run",r.get("run")))
        require(old==digest(base/"audit.json"),stage)
    require(sources.keys()==archive.keys()==prev.keys() and len(prev)==248,"Missing historical runs")
    return sources,archive


def log_counts(path,jobs):
    """Count all allocated slots, with the drain marker excluded from available slot-time."""
    actual = {j["job"]:0 for j in jobs}
    end = max(r["completion_time_s"] for r in jobs)
    job_ticks = gpu = fallback = host = strict = host_gpu = strict_gpu = 0
    last = None
    with gzip.open(path/"rounds.jsonl.gz","rb") as f:
        for tick,step in enumerate(map(json.loads,f)):
            t = (tick+1)*300
            require(step["round"]==tick and step["interval_start_s"]==t and t<=end,path)
            last = step
            occupied = 0
            for e in step["running"]:
                n = sum(x[1] for x in e["nodes"])
                g,v,fraction,cap = (e[k] for k in ("gpu_samples_per_s","effective_samples_per_s",
                                                  "fraction","host_cap"))
                eligible = g*fraction
                require(0<fraction<=1 and 0<v<=g+1e-9 and n>0 and
                        isclose(v,eligible if cap is None else min(cap,eligible),abs_tol=1e-9),path)
                actual[e["job"]] += 1
                job_ticks += 1
                occupied += n
                fallback += n*(e["evidence"]!="exact")
                if v<g-1e-9:
                    host += 1
                    host_gpu += n
                if v<eligible-1e-9:
                    strict += 1
                    strict_gpu += n
            require(occupied<=128,path)
            gpu += occupied
    require(last and last["interval_start_s"]==end and not last["running"] and not last["pending"]
            and all(actual[j["job"]]*300==j["jct_s"]-j["queue_s"] for j in jobs),path)
    return dict(zip(COUNTS,(end//300-1,job_ticks,gpu,fallback,host,strict,host_gpu,strict_gpu),strict=True))


def extract():
    plan = load(BASE/"protocol.json")
    require(plan["panels"]==list(SCENES) and plan["policies"]==list(ARMS)
            and plan["cells"]==[list(c) for a in ARMS[2:6] for c in cells()
                                if c[-1]==a and c[0]==SCENES[0]],"Changed W1 plan")
    archive,jobs = history()
    rates,rate_hash = load(ORACLE),digest(ORACLE)
    inputs,sources,records = {},[],[]
    for i,c in enumerate(cells(),1):
        scene,group,s,a = c
        if c[:3] not in inputs:
            inputs[c[:3]] = expected(scene,s,rates,rate_hash)
        requests,times,meta = inputs[c[:3]]
        ledger,stage = origin(c)
        old = archive.get(c)
        name = old["run"] if old else run_name(c)
        path = RESULTS/stage/"runs"/name
        done = load(path/"complete.json")
        hashes = done["files"]
        receipt = digest(path/"complete.json")
        require({"jobs.json","rounds.jsonl.gz","slots.jsonl.gz","run.json"}<=hashes.keys()
                and all(digest(path/k)==v for k,v in hashes.items()),path)
        m = load(path/"run.json")
        require(m["arm"]==a and m["seed"]==s and m["group"]=="B" and m["loader_per_gpu"]==meta["beta"]
                and m["trace_sha256"]==meta["trace_sha256"],path)
        raw = sorted(load(path/"jobs.json"),key=lambda r:r["job"])
        batch = [{k:r[k] for k in (*INPUTS,*OUTCOMES)} for r in raw]
        check_jobs(batch,name)
        if old:
            require(old["inputs"]==meta["inputs"] and old["complete_sha256"]==receipt
                    and batch==jobs[c],"Changed archive "+name)
        else:
            require(done["protocol_sha256"]==m["protocol_sha256"]==digest(BASE/"protocol.json")
                    and m["scene"]==scene and m["overhead"]=="arena",name)
        require(signature(batch)==meta["inputs"]
                and [{k:r[k] for k in INPUTS} for r in batch]==requests,name)
        counts = log_counts(path,batch)
        if not old:
            stats = m["stats"]
            require(all(counts[k]==stats["slot_gpu_rounds" if k=="gpu_rounds" else k] for k in
                        ("gpu_rounds","job_rounds","fallback_gpu_rounds","input_binding_actual")),name)
        key = dict(workload=f"W{SCENES.index(scene)+1}",scene=scene,group=group,seed=s,arm=a)
        sources.append(dict(**key,stage=stage,run=name,archive=ledger,
                            audit_sha256=old["audit_sha256"] if old else "",complete_sha256=receipt,
                            jobs_sha256=hashes["jobs.json"],rounds_sha256=hashes["rounds.jsonl.gz"],
                            **meta,**counts))
        records.extend(dict(**key,submission_time_s=t,**r) for t,r in zip(times,batch,strict=True))
        if i%35==0:
            print(i,"raw ledgers checked",flush=True)
    require(len(inputs)==40 and len(sources)==280 and len(records)==89600,"Incomplete grid")
    return {"jobs.csv.gz":render(records),"sources.csv":render(sources)}


def portable(data):
    raw = list(decode(data["sources.csv"]))
    sources = {seed_key(r):r for r in raw}
    require(len(raw)==len(sources)==280 and set(sources)==set(cells()),"Changed sources")
    groups,clocks_by_job = defaultdict(list),{}
    for r in decode(data["jobs.csv.gz"]):
        c = seed_key(r)
        record = job_fields(r)
        t = int(r["submission_time_s"])
        key = (*c[:3],r["job"])
        require(r["workload"]==sources[c]["workload"] and t>=300 and
                record["arrive_round"]==max(0,(t-301)//300) and clocks_by_job.setdefault(key,t)==t,c)
        groups[c].append(record)
    require(groups.keys()==sources.keys(),"Incomplete paired records")
    blocks,paired = {},{}
    for c in cells():
        js,r = groups[c],sources[c]
        check_jobs(js,r["run"])
        require((r["archive"],r["stage"])==origin(c) and r["workload"]==f"W{SCENES.index(c[0])+1}"
                and paired.setdefault(c[:3],r["inputs"])==signature(js)==r["inputs"]
                and sum(j["input_iter"] for j in js)==int(r["iterations"])
                and sum(j["input_iter"]*j["batch"] for j in js)==int(r["samples"]),c)
        block = blocks[c] = {(c[2],j["job"]):clocks(j) for j in js}
        n,h,g,fb,l,b,x,y = (int(r[k]) for k in COUNTS)
        require(n==max(j["completion_time_s"] for j in js)//300-1 and
                sum(t-q for t,q,w in block.values())==300*h and 0<h<=g<=128*n and
                0<=fb<=g and 0<=b<=l<=h and 0<=y<=x<=g and b<=y and l<=x,c)
    return sources,blocks
