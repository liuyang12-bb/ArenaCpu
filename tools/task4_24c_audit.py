"""Task 4.24C manifest, replay and portable ledger checks. No simulator calls."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import sleep
from unittest.mock import patch
import argparse
import gzip

from task4_14_stats import INPUTS, OUTCOMES, render, signature
import task4_15_audit as policy
from task4_24c_run import (BASE, PROTOCOL, CELLS, SCENES, ARMS, SEEDS, ROOT, prev, archive,
                           source, folder, design, parent_rows, receipt, code, require,
                           digest, read_json, write_json)


VERIFIERS = ("task4_24c_audit","task4_15_audit","task4_14_stats","task4_13_verify","task4_11_verify",
             "task4_10_audit","task4_9_audit","task4_5_verify","task4_5_audit","task3_9_slots")
KEYS = ("job_rounds","slot_gpu_rounds","slot_reconfigs","slot_reconfig_s","multi_decisions",
        "nondefault_decisions","nondefault_jobs","nondefault_rounds","input_binding_actual",
        "fallback_gpu_rounds","active_contracts","native_guard_skips","opaque_rounds","rounds")
CODES = {sc:w for w,sc in SCENES.items()}


def independent(path,src,m,frozen,jobs):
    with (patch.object(policy.legacy,"BACKGROUND",src),
          patch.object(policy.legacy,"check_service",policy.check_service)):
        checks=policy.legacy.verify(path)
    require(checks["mq_violations"]==checks["slot_resumes"]==0,"Unexpected restart or queue ordering")
    rates=policy.tables(src,m["freeze_sha256"],frozen["beta"])
    m=dict(m,improved_gpu=m["policy"]=="balance")
    stats=policy.contracts(path,m,jobs,rates,checks)
    if m["improved_gpu"]:
        nodes=policy.topology(src/"holdout/inputs"/f'm30_l3_s{m["seed"]}'/"sim_cluster_spec.json")
        policy.targets(path,m,jobs,nodes,rates,policy.available(rates.rates,False),checks,stats)
    return {k:stats[k] for k in KEYS}


def one(c,stamp,refs,full):
    sc,g,s,a=c
    src=source(c)
    path=folder(c)
    ref=refs.get(path.name)
    baseline=refs[prev.name((sc,g,s,"Joint"))]
    m=receipt(c,stamp,refs)
    frozen=read_json(src/"freeze.json")
    meta=frozen["inputs"][f"m30_l3_s{s}"]
    inp=src/"holdout/inputs"/f"m30_l3_s{s}"
    lab=src/"holdout/levels"/f"balanced_s{s}.json"
    bits=prev.SWITCHES[a]
    gpu,short,host,cpu,ap=(k in bits for k in "GQHCA")
    require(m["mq_period"]==12 and m["mq_scenario"]=="balanced"
            and m["queue_mode"]==("short" if short else "fifo") and (m["policy"]=="balance")==gpu
            and m["active_cpu"]==cpu and m["host_aware"]==host and m["ap_selected"]==ap
            and not (m["active_cache"] or m.get("move_ram") or m["direct_only"] or m["capped"])
            and m["overhead"]=="arena" and (m["cpu"],m["ram"],m["supply"])==(6,62.5,1)
            and m["route"]=="ends" and m["read_mapping"]==["ends","pdt"]
            and m["loader_per_gpu"]==frozen["beta"] and m["loader_ratio"]==frozen["beta"]/6
            and m["arena_commit"]==frozen["oracle"]["arena_commit"]
            and m["arena_db_sha256"]==frozen["oracle"]["arena_db_sha256"]
            and m["eligible_layouts"]=="native" and m["ap_source"]=="estimate_ratios"
            and m["host_response"]=="min_relative_and_budgeted_input","Unmatched switches "+path.name)
    if m["stage"]=="task4_15":
        require(m["improved_gpu"]==gpu and m["switches"]==bits and m["ap_forecast"]==(ap and host)
                and m["acceleration"]["native_failure_cache"]== (not gpu),"4.15 settings")
    else:
        # 4.13 records execution of the host preview under ap_forecast. It can forecast
        # the GPU-first fixed plan without optimizing AP; the committed choice is audited.
        require(m["stage"]=="task4_13" and a in ("Fixed","Joint") and m["ap_forecast"],"Wrong archive")
    require((path/"bridge.json").exists()==gpu and (path/"targets.jsonl.gz").exists()==gpu
            and digest(lab)==m["levels_sha256"]==frozen["levels"][lab.name]
            and meta==read_json(inp/"meta.json") and all(digest(inp/file)==meta[k+"_sha256"]==m[k+"_sha256"]
            for k,file in (("trace","simulate_trace_philly.csv"),("topology","sim_cluster_spec.json"),
                           ("labels","labels.json"))),"Input fingerprints")
    rows=sorted(read_json(path/"jobs.json"),key=lambda j:j["job"])
    jobs={r["job"]:r for r in rows}
    require(len(rows)==len(jobs)==320 and signature(rows)==baseline["inputs"]
            and all(r["reference_source"]=="requested_official_exact" for r in rows)
            and Counter(r["template"] for r in rows)==meta["templates"]
            and Counter(str(r["requested_gpus"]) for r in rows)==meta["cards"],"Job mismatch "+path.name)
    if ref and not full:
        counts={k:int(ref[k]) for k in KEYS}
    else:
        counts=independent(path,src,m,frozen,jobs)
        if ref:
            require(all(counts[k]==int(ref[k]) for k in KEYS),"Archive counters")
    clocks={j:policy.clocks(r) for j,r in jobs.items()}
    markers=policy.metrics(clocks)
    span=max(j["completion_time_s"] for j in rows)-300
    require(all(v[1]==v[2] for v in clocks.values()) and
            sum(j-q for j,q,_ in clocks.values())==counts["job_rounds"]*300
            and span//300==counts["rounds"]-1 and span%300==0
            and counts["slot_gpu_rounds"]<=128*(span//300)
            and counts["input_binding_actual"]<=counts["job_rounds"]
            and (ap or counts["nondefault_decisions"]==counts["nondefault_rounds"]==0)
            and (cpu or not counts["active_contracts"]),"Timing or counters "+path.name)
    settings=dict(workload=CODES[sc],scene=sc,group=g,seed=s,arm=a,switches=bits,run=path.name)
    desc=dict(**settings,lookup=archive(c).name if archive(c) else "task4_24c",
              file=path.relative_to(ROOT).as_posix(),complete_sha256=digest(path/"complete.json"),
              inputs=baseline["inputs"],freeze_sha256=m["freeze_sha256"],commit=m["arena_commit"],
              jobs=320,wall_s=m["wall_seconds"],beta=frozen["beta"],span_s=span,
              capacity_gpu_rounds=128*(span//300),**{k+"_s":v for k,v in markers.items()},**counts)
    ledger=[{**settings,**{k:r[k] for k in (*INPUTS,*OUTCOMES)}} for r in rows]
    return dict(run=desc,jobs=ledger)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch",action="store_true")
    p.add_argument("--full",action="store_true",help="Rebuild even the signed historical execution counters")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    stamp=digest(PROTOCOL)
    spec=design()
    require(spec==read_json(PROTOCOL),"Protocol drift")
    refs=parent_rows()
    codepins=code(VERIFIERS)
    todo=CELLS.copy()
    while todo:
        ready=[c for c in todo if (folder(c)/"complete.json").is_file()]
        if not ready:
            require(args.watch,"Missing "+str(todo[0]))
            sleep(8)
            continue
        for c in ready:
            path=folder(c)
            cache=BASE/"checks"/(path.name+".json")
            key=dict(protocol=stamp,checkers=codepins,receipt=digest(path/"complete.json"))
            previous=read_json(cache) if cache.exists() and not (args.verify or args.full) else None
            if previous and previous["tag"]==key:
                receipt(c,stamp,refs)
            else:
                summary=one(c,stamp,refs,args.full)
                if args.verify:
                    require(read_json(cache)==dict(tag=key,data=summary),"Cached ledger drift")
                else:
                    write_json(cache,dict(tag=key,data=summary))
            todo.remove(c)
            if len(todo)%8==0 or not archive(c):
                print(len(CELLS)-len(todo),path.name,flush=True)
    require(design()==spec and codepins==code(VERIFIERS),"Audit source drift")
    runs,jobs=[],[]
    for c in CELLS:
        d=read_json(BASE/"checks"/(folder(c).name+".json"))["data"]
        runs.append(d["run"])
        jobs.extend(d["jobs"])
    require(len(runs)==168 and len(jobs)==53760 and len(refs)==104,"Missing results")
    pins={}
    for name,records in (("runs.csv",runs),("jobs.csv.gz",jobs)):
        raw=render(records)
        pins[name]=sha256(raw).hexdigest()
        path=BASE/name
        if args.verify:
            require((gzip.decompress(path.read_bytes()) if name.endswith(".gz") else path.read_bytes())==raw,name)
        else:
            path.write_bytes(gzip.compress(raw,mtime=0) if name.endswith(".gz") else raw)
    report=dict(protocol=stamp,verified=True,checkers=codepins,new=64,reused=104,jobs=len(jobs),
                raw_checks="all 168 receipts, files, input pairings, clocks; 64 new raw slot, queue, LP, AP and CPU verifications",
                previous="104 audited counters from authenticated parent runs.csv, --full to rebuild",
                uncompressed_sha256=pins)
    if args.verify:
        require(read_json(BASE/"audit.json")==report,"Changed audit")
    else:
        write_json(BASE/"audit.json",report)


if __name__=="__main__":
    main()
