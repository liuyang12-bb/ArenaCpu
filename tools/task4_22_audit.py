"""Verify all new TUNE / SRTF replays independently from event files.

Check slot continuity, starts, charges, progress, loader service, per-node
budgets, GPU-first plans, ideal or proportional TUNE grants and matched
per-occupied-card service at the same placement. No source replay calls.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import StringIO
import gzip
import json
from time import sleep
from unittest.mock import patch

from task2_8_prepare import digest,read_json,write_json
from task2_9_analyze import topology
from task3_1_audit import require
import task3_9_slots as slots
from task4_7_matrix import code
from task4_11_verify import close
from task4_13_verify import BudgetRates
from task4_22_arena import SOURCES, BASE, name

CHECKERS = ("task4_22_audit","task3_9_slots","task4_11_verify","task4_13_verify","task4_9_audit","task4_5_audit")
TAGS = ("job_rounds","gpu_rounds","fallback_gpu_rounds","bound","no_plan","eligible",
        "gain_vs_installed","cpu_changed","cache_changed","quota_changed","hosts","cohost",
        "gain_vs_occupied","loss_vs_occupied","tie_vs_occupied","cache_above_fair",
        "cpu_above_fair","cpu_below_fair","ideal","demoted","cpu_spare","ram_spare",
        "node_cpu","node_cache","full_gpu_nodes","shared_gpu_nodes","extra_cpu_demand",
        "extra_cache_demand","cohost_extra","host_full_gain","host_full_loss",
        "exclusive_gain","exclusive_loss")


def at(rates,mk,tag,g,quotas):
    data = rates.scores("ends",mk,tag,g,quotas)
    return next(iter(data[-1].values()))[0]


@lru_cache(maxsize=8)
def get_rates(src,beta):
    return BudgetRates(src,beta)


@lru_cache(maxsize=5000)
def demand(rates,mk,tag,g,h,w,limit):
    rows = []
    for x in set([limit*6]+[w*c for c in rates.host["cpu_per_gpu"] if w*c<=limit*6]):
        for y in rates.host["ram_gb_per_gpu"]:
            if w*y<=limit*62.5:
                rows.append((-at(rates,mk,tag,g,((w,x,w*y),)*h),x,w*y))
    neg,c,m = min(rows)
    return c,m,-neg


def srtf_phase(d,arrivals,ended,*args):
    require(arrivals or ended, "Unexpected external dispatch")


def audit(cell,stamp,sign,force):
    scene,group,seed,arm = cell
    dst = BASE/"runs"/name(cell)
    doc = dst/"complete.json"
    done = read_json(doc)
    source = SOURCES[scene]
    meta = read_json(dst/"run.json")
    freeze = read_json(source/"freeze.json")
    spec = freeze["inputs"][f"m30_l3_s{seed}"]
    arena = arm=="Arena-Tune"
    tune = arm.endswith("-Tune")
    require(done["protocol_sha256"]==stamp==meta["protocol_sha256"] and
            done["freeze_sha256"]==digest(source/"freeze.json")==meta["freeze_sha256"] and
            all(digest(dst/f)==h for f,h in done["files"].items()) and
            all(meta[k]==spec[k] for k in ("trace_sha256","labels_sha256","topology_sha256")) and
            [meta[k] for k in ("scene","group","seed","arm")]==cell and
            meta["active_cache"]==meta["active_cpu"]==tune and not meta["ap_selected"] and
            meta["route"]=="ends" and meta["loader_per_gpu"]==freeze["beta"] and
            meta["direct_only"]==(group=="D"), "Replay drift "+dst.name)
    cache = BASE/"checks"/(dst.name+".json")
    label = dict(receipt=digest(doc),protocol=stamp,checkers=sign)
    if cache.exists() and not force:
        tmp=read_json(cache)
        if tmp["tag"]==label:
            return tmp["row"]
    rates = get_rates(source,freeze["beta"])
    nodes=topology(source/"holdout/inputs"/f"m30_l3_s{seed}"/"sim_cluster_spec.json")
    jobs={j["job"]:j for j in read_json(dst/"jobs.json")}
    require(len(jobs)==320 and len(nodes)==42 and sum(k for g,k in nodes.values())==128,"Cohort")
    if arena:
        import task4_9_audit as native
        with patch.object(native,"BACKGROUND",source):
            network,timing=native.arrivals_and_slots(dst,native.load_run(dst))
            require(network==nodes,"Topology changed")
    else:
        with patch.object(slots,"phases",srtf_phase):
            timing=slots.verify_slots(dst,nodes)
    stats=Counter()
    with gzip.open(dst/"rounds.jsonl.gz","rb") as stream:
        for row in map(json.loads,stream):
            occ,cores,ram,peers=Counter(),Counter(),Counter(),Counter()
            for item in row["running"]:
                for n,w,c,m in item["nodes"]:
                    occ[n]+=w
                    peers[n]+=1
                    cores[n]+=c
                    ram[n]+=m
            for n,width in occ.items():
                cap=nodes[n][1]
                require(width<=cap and cores[n]<=6*cap+1e-8 and ram[n]<=62.5*cap+1e-8,"Budget")
                stats["full_gpu_nodes"]+=width==cap
                stats["shared_gpu_nodes"]+=peers[n]>1
                stats["cpu_spare"]+=cap*6-cores[n]
                stats["ram_spare"]+=cap*62.5-ram[n]
                stats["node_cpu"]+=cap*6
                stats["node_cache"]+=cap*62.5
            for item in row["running"]:
                job=jobs[item["job"]]
                mk,tag,g=job["model_key"],job["template"],item["gpu"]
                parts=sorted(item["nodes"])
                quotas=tuple((w,c,m) for n,w,c,m in parts)
                w,c,m=quotas[0]
                h=len(parts)
                require(arena or w*h==job["requested_gpus"],"Changed SRTF width")
                cap=nodes[parts[0][0]][1]
                equal=tuple((k,k*cap/occ[n]*6,k*cap/occ[n]*62.5) for n,k,_,_ in parts)
                fair=((w,6*w,62.5*w),)*h
                ref=at(rates,mk,tag,g,fair)
                shared=at(rates,mk,tag,g,equal)
                ci,mi,ideal=demand(rates,mk,tag,g,h,w,cap)
                dk,scalar,direct,f,pipe,opts=rates.scores("ends",mk,tag,g,quotas)
                plan=next(iter(opts))
                v,gpu,limit,load=opts[plan]
                require((group=="B" or direct) and (item["evidence"]=="exact")==direct and
                        (list(plan) if plan else None)==item["ap"]==item["best_ap"] and
                        item["pipe"]==pipe and all(close(item[k],a) for k,a in
                        (("scalar",scalar),("fraction",f),("host_cap",limit),("gpu_samples_per_s",gpu),
                         ("effective_samples_per_s",v),("gpu_first_effective",v))), "Rate/plan drift")
                if tune:
                    require(v>=ref-1e-8 and quotas in (fair,((w,ci,mi),)*h),"Invalid TUNE grant")
                    require(quotas!=fair or (ci,mi)==(6*w,62.5*w) or ci>6*w or mi>62.5*w,
                            "Unnecessary fair switch")
                else:
                    require(all(close(x,y) for q,b in zip(quotas,equal) for x,y in zip(q,b)),
                            "Share drift")
                require(all(-1e-9<=s<=r[1]*freeze["beta"]/6+1e-9 for s,r in zip(load,quotas)),
                        "Worker budget")
                higher,lower = v>shared+1e-8,v<shared-1e-8
                colocated=any(peers[n]>1 for n,*_ in parts)
                full=all(occ[n]==cap for n,*_ in parts)
                stats["job_rounds"]+=1
                stats["gpu_rounds"]+=h*w
                stats["fallback_gpu_rounds"]+=0 if direct else h*w
                stats["bound"]+=v<gpu*f-1e-9
                stats["no_plan"]+=plan is None
                stats["eligible"]+=len(opts)>1
                stats["gain_vs_installed"]+=v>ref+1e-8
                stats["hosts"]+=h
                stats["cpu_changed"]+=sum(not close(q[1],b[1]) for q,b in zip(quotas,equal))
                stats["cache_changed"]+=sum(not close(q[2],b[2]) for q,b in zip(quotas,equal))
                stats["quota_changed"]+=any(not close(x,y) for q,b in zip(quotas,equal) for x,y in zip(q,b))
                stats["cohost"]+=colocated
                stats["gain_vs_occupied"]+=higher
                stats["loss_vs_occupied"]+=lower
                stats["tie_vs_occupied"]+=not (higher or lower)
                stats["cache_above_fair"]+=m>62.5*w
                stats["cpu_above_fair"]+=c>6*w
                stats["cpu_below_fair"]+=c<6*w
                stats["ideal"]+=(c,m)==(ci,mi)
                stats["demoted"]+=tune and (c,m)!=(ci,mi)
                stats["extra_cpu_demand"]+=ci>6*w
                stats["extra_cache_demand"]+=mi>62.5*w
                stats["cohost_extra"]+=colocated and ci>6*w
                stats["host_full_gain"]+=full and higher
                stats["host_full_loss"]+=full and lower
                stats["exclusive_gain"]+=not colocated and higher
                stats["exclusive_loss"]+=not colocated and lower
    require(stats["job_rounds"]==timing["slot_job_rounds"] and stats["gpu_rounds"]==timing["slot_gpu_rounds"]
            and not stats["host_full_loss"] and (not tune or (stats["cpu_changed"]==meta["ap_stats"]["active_node_contracts"]
            and stats["cache_changed"]==meta["ap_stats"]["tune_cache_changes"]
            and stats["ideal"]==meta["ap_stats"]["tune_ideal"] and
            stats["demoted"]==meta["ap_stats"].get("tune_self_fallback",0)+meta["ap_stats"].get("tune_peer_fallback",0))),
            "Counter reconciliation "+dst.name)
    output=dict(scene=scene,group=group,seed=seed,arm=arm,run=dst.name,receipt=label["receipt"],
                job_hash=digest(dst/"jobs.json"),wall_s=meta["wall_seconds"],**{k:stats[k] for k in TAGS},
                **{k:timing[k] for k in ("slot_reconfigs","slot_charge_s","slot_resumes","slot_decisions")},
                self_fallback=meta["ap_stats"].get("tune_self_fallback",0),
                peer_fallback=meta["ap_stats"].get("tune_peer_fallback",0))
    if force!="verify":
        write_json(cache,dict(tag=label,row=output))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--fresh",action="store_true")
    parser.add_argument("--test",action="store_true")
    a=parser.parse_args()
    (BASE/"checks").mkdir(exist_ok=True)
    tasks={}
    sign=code(CHECKERS)
    hashes={}
    for proto in ("srtf","arena"):
        src=BASE/(proto+"_protocol.json")
        plan=read_json(src)
        require(code(plan["code"])==plan["code"],"Changed protocol code")
        hashes[proto]=digest(src)
        for c in plan["cells"]:
            require(name(c) not in tasks,"Duplicate")
            tasks[name(c)]=(c,hashes[proto])
    require(len(tasks)==144,"Size")
    if a.test:
        tasks={k:v for k,v in tasks.items() if k.startswith("w90-quad-125_B_53101_")}
    records={}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        while len(records)!=len(tasks):
            todo={pool.submit(audit,c,stamp,sign,"verify" if a.verify else a.fresh):k
                  for k,(c,stamp) in tasks.items() if k not in records and
                  (BASE/"runs"/k/"complete.json").exists()}
            if not todo:
                require(a.watch,"Missing replay")
                sleep(5)
            for f in as_completed(todo):
                k=todo[f]
                records[k]=f.result()
                print(len(records),k,flush=True)
    if a.test:
        return
    buf=StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(next(iter(records.values()))),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records[k] for k in sorted(records))
    raw=buf.getvalue().encode()
    check=dict(verified=True,replays=len(records),executions=len(records)*320,
               checkers=sign,protocols=hashes,resources_sha256=sha256(raw).hexdigest())
    require(sign==code(CHECKERS),"Changed audit code")
    if a.verify:
        require(raw==(BASE/"resources.csv").read_bytes() and check==read_json(BASE/"audit.json"),
                "Independent audit mismatch")
    else:
        (BASE/"resources.csv").write_bytes(raw)
        write_json(BASE/"audit.json",check)
    print(check)


if __name__=="__main__":
    main()
