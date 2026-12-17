"""Baseline adapter sharing Task 4.13's workload, host allocator, AP and service code."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_simulate import HostModel, advance
from task3_3_audit import CATALOG, ORACLE
from task3_8_plan import WIDTHS, device
from task3_9_slots import occupancy, verify_slots
from task4_4_verify import INPUTS, require
from task4_6_model import selection
from task4_9_policy import Contracts
from task4_10_policy import Service, POOLS
from task4_10_resume import solve
from task4_13_verify import BudgetRates, recount
from task4_14_allocate import fixed_fifo, gavel, place
import task4_14_afs as afs
import task4_14_sia as sia

PARENT = ROOT/"results/task4_13/confirm"
ARMS = ("FCFS","Gavel-TP","Sia-MIP","AFS-L","AFS-Host")
PERIOD = 300


def signature(records):
    return sha256(json.dumps([[r[k] for k in INPUTS] for r in records]).encode()).hexdigest()


def inputs(scene,group,seed):
    """Load requests from trace and labels alone. Verify against the frozen job signature."""
    folder = PARENT/scene
    freeze = read_json(folder/"freeze.json")
    d = folder/"holdout"/"inputs"/f"m30_l3_s{seed}"
    meta = freeze["inputs"][d.name]
    trace, spec, labels = d/"simulate_trace_philly.csv",d/"sim_cluster_spec.json",d/"labels.json"
    tagfile = folder/"holdout"/"levels"/f"balanced_s{seed}.json"
    require(meta==read_json(d/"meta.json") and freeze["levels"][tagfile.name]==digest(tagfile)
            and meta["trace_sha256"]==digest(trace) and meta["labels_sha256"]==digest(labels)
            and meta["topology_sha256"]==digest(spec) and freeze["route"]=="ends","Source drift")
    labels,levels = read_json(labels),read_json(tagfile)
    nodes = topology(spec)
    caps = dict(nodes.values())
    rates = selection(group,read_json(ORACLE/"gpu_rates.json"))
    jobs = {}
    with trace.open(encoding="utf-8-sig",newline="") as stream:
        for idx,row in enumerate(csv.DictReader(stream),1):
            name = f"job_{idx:03d}"
            n,g,b = int(row["num_gpu"]),row["gpu_type"],int(row["batch_size"])
            mk = row["model_name"].replace("__","_")+"_"+str(b)
            dk = device(g,n,caps[g])
            v,exact = rates[mk][dk]
            sec = round(b/v,3)
            work = int(row["num_iteration"])//5
            require(exact and work>0 and v==b/sec and name in levels,"Missing requested layout")
            t = max(0,(int(row["submission_time"])-301)//300)
            jobs[name] = dict(job=name,arrive_round=t,batch=b,model_key=mk,input_iter=work,
                family=row["model_name"].split("__")[0],requested_gpus=n,k_samples_per_s=v,
                reference_seconds=sec*work,reference_device_key=dk,reference_source="requested_official_exact",
                template=labels[row["job_id"]],remaining_iterations=float(work),changes=0,debt_s=0,queue_s=0)
    with (PARENT/"runs.csv").open(encoding="utf-8-sig",newline="") as stream:
        signatures = [r["inputs"] for r in csv.DictReader(stream) if r["scene"]==scene
                      and r["group"]==group and int(r["seed"])==seed]
    require(len(jobs)==len(labels)==len(levels)==320 and signatures==[signature(jobs.values())]*3,
            "4.13 pairing failed")
    return jobs, nodes, rates, freeze, meta


def choose(arm, ready, prev, nodes, table, offers, caps):
    if not ready:
        return {n:[""]*w for n,(_,w) in nodes.items()}
    if arm=="FCFS":
        return fixed_fifo(ready,offers,nodes,table,prev)
    if arm=="AFS-Host":
        ready = [dict(j,model_key=(j["model_key"],j["template"])) for j in ready]
    routine = {"Gavel-TP":gavel,"AFS-L":afs.allocate,"AFS-Host":afs.allocate,"Sia-MIP":sia.allocate}[arm]
    allocation = routine(ready,offers,caps,prev)
    require(all(v in offers[j["model_key"]] for j in ready
                if (v:=allocation.get(j["job"])) is not None),"Invalid GPU offer")
    return place(allocation,nodes,table)


def make_offers(active, nodes, rates, jobs, service):
    pools = dict(nodes.values())
    result = {}
    for j in jobs.values():
        mk,t = j["model_key"],j["template"]
        label = (mk,t) if active else mk
        if label in result:
            continue
        row = result[label] = {}
        for g,cap in pools.items():
            for n in WIDTHS:
                k = device(g,n,cap)
                if k in rates[mk]:
                    w = min(n,cap)
                    row[g,n] = service.nominal(mk,t,g,n//w,w) if active else rates[mk][k][0]
    return result


def grants(nodes,table):
    loc = occupancy(table,nodes,"new grant ")
    out,queue = {},[]
    for k,row in sorted(loc.items()):
        g = nodes[next(iter(row))][0]
        w = sum(row.values())
        require(w in WIDTHS and all(nodes[n][0]==g for n in row) and len(set(row.values()))==1,
                "Invalid shape")
        out[k] = g,w
        queue.append(NS(uuid=k,alias=k,resource_quota=NS(gpu_type=g,locality=tuple(row.values())),
                        resource_alloc=NS(node_to_gpu_table={n:range(count) for n,count in row.items()})))
    return out,queue


def simulate(cell,out,recorded=None):
    """Only arrivals and releases trigger decisions, as in the 4.13 execution ledger.

    In a parity test, inject the saved physical placements, never service rates.
    The same Service.snapshot used by Joint commits AP, CPU, and timing charges.
    """
    scene,group,seed,arm = cell
    jobs,nodes,rates,freeze,meta = inputs(scene,group,seed)
    host = HostModel(read_json(CATALOG),"share",6,62.5,"cards")
    active = arm in ("AFS-Host","Joint")
    caps = Counter()
    for g,w in nodes.values():
        caps[g] += w
    require(len(nodes)==42 and set(caps.values())=={32} and len(caps)==4,"Topology")
    s = NS()
    def seconds(model,batch,gpu,loc):
        h = len(loc)
        return batch/rates[model][f"{h}_{gpu}_{h}_n_{loc[0]}_d"][0]
    engine = NS(records=jobs,host=host,scheduler=s,interval=PERIOD,round=0,
                capacity={n:(w,n) for n,(_,w) in nodes.items()},gpu_time=seconds,
                exact={(m,k) for m in rates for k,(_,b) in rates[m].items() if b},
                tune=lambda n:min(40,10*n),**{k:Counter() for k in
                ("support","choices","gpu_rounds","slow_rounds","lost_gpu_rounds")})
    arrivals = defaultdict(list)
    for j in jobs.values():
        arrivals[j["arrive_round"]].append(j["job"])
    prior = {n:[""]*w for n,(_,w) in nodes.items()}
    prev,live,ended = {},{},set()
    quiet = events = 0
    with (patch.dict(POOLS,freeze["pools"]),patch.object(Contracts,"solve",solve),
          gzip.open(out/"rounds.jsonl.gz","wt",compresslevel=1,encoding="utf8") as engine.events,
          gzip.open(out/"slots.jsonl.gz","wt",compresslevel=1,encoding="utf8") as slots):
        service = Service(engine,rates,freeze["pool"],"Joint" if active else "S0")
        service._committing = True
        require(service.model.ratio==freeze["beta"]/6 and
                {k:list(v) for k,v in service.model.clock.items()}==freeze["dp_service"],"Clocks")
        offers = make_offers(active,nodes,rates,jobs,service)
        for tick in range(250000):
            now = (tick+1)*PERIOD
            s.global_timer = now+PERIOD
            for k in ended:
                del live[k]
                prev.pop(k,None)
            for k in arrivals[tick]:
                live[k] = jobs[k]
            engine.reschedules = set()
            if arrivals[tick] or ended:
                if recorded is not None:
                    entry = json.loads(next(recorded))
                    require(entry["round"]==tick and entry["before"]==prior,"Parity trajectory changed")
                    table = entry["after"]
                else:
                    table = choose(arm,list(live.values()),prev,nodes,prior,offers,caps)
                changed = {j for n,row in table.items() for i,j in enumerate(row) if j and prior[n][i]!=j}
                print(json.dumps(dict(round=tick,before=prior,after=table,changed=sorted(changed)),
                                 separators=(",",":")),file=slots)
                prev,s.running_job_queue = grants(nodes,table)
                require(prev.keys()<=live.keys() and (prev or not live),"Unserved/unknown job")
                for obj in s.running_job_queue:
                    obj.model_name,obj.batch_size = jobs[obj.uuid]["model_key"],jobs[obj.uuid]["batch"]
                s.pending_job_queue = [NS(alias=k) for k in live if k not in prev]
                engine.reschedules,prior = changed,table
                events += 1
            else:
                quiet += 1
            service.snapshot(False)
            ended = set()
            for k,j in live.items():
                if k not in prev:
                    j["queue_s"] += PERIOD
                    continue
                j["remaining_iterations"],j["debt_s"] = advance(j["remaining_iterations"],
                    j["rate_iterations_per_s"],PERIOD,j["debt_s"])
                if not j["remaining_iterations"]:
                    ended.add(k)
                    j.update(completion_time_s=now+PERIOD,jct_s=now-j["arrive_round"]*PERIOD)
            if not live and tick>=meta["rounds"]-1:
                break
        else:
            raise RuntimeError("Incomplete drain")
    require(len(jobs)==320 and all(j.get("completion_time_s") and not j["remaining_iterations"]
            and not j["debt_s"] for j in jobs.values()),"Incomplete ledger")
    write_json(out/"jobs.json",list(jobs.values()))
    info = dict(stage="task4_14",scene=scene,group=group,seed=seed,arm=arm,route="ends",
                overhead="arena",fast_quiet=True,quiet_rounds=quiet,rounds=meta["rounds"],swap_exceptions=0,
                decision_events=events,clock_rows=engine.round,loader_per_gpu=freeze["beta"],
                trace_sha256=meta["trace_sha256"],topology_sha256=meta["topology_sha256"],
                labels_sha256=meta["labels_sha256"],input_signature=signature(jobs.values()),
                active_cpu=active,ap_selected=active,ap_stats=dict(service.stats),gpu_rounds=dict(engine.choices))
    write_json(out/"run.json",info)
    return info


def audit(path):
    """Use the existing independent physical-slot verifier and rank-level rate oracle.

    The RHD phase counters are specific to Crius and therefore inapplicable to these policies.
    """
    import task3_9_slots as check
    info = read_json(path/"run.json")
    scene,group,seed,arm = (info[k] for k in ("scene","group","seed","arm"))
    source,nodes,_,freeze,meta = inputs(scene,group,seed)
    jobs = {j["job"]:j for j in read_json(path/"jobs.json")}
    require(jobs.keys()==source.keys() and signature(jobs.values())==signature(source.values())
            and info["loader_per_gpu"]==freeze["beta"] and info["trace_sha256"]==meta["trace_sha256"],
            "Changed trace or beta")
    def phase(d,arrivals,ended,waiting,current,pending,partial,stats,context):
        require(arrivals or ended,context+" spurious decision")
        if arm in ("Gavel-TP","FCFS"):
            require(not (pending-arrivals-waiting),context+" preemption")
        if arm in ("Gavel-TP","FCFS"):
            counts = occupancy(d["after"],nodes,context)
            for k,loc in counts.items():
                require(sum(loc.values())==jobs[k]["requested_gpus"],context+" fixed width")
                if arm=="FCFS":
                    require(nodes[next(iter(loc))][0]==jobs[k]["reference_device_key"].split("_")[1]
                            and (k not in d["changed"] or jobs[k]["start_time_s"]==(d["round"]+1)*300),
                            context+" FCFS migration")
    with patch.object(check,"phases",phase):
        counts = verify_slots(path,nodes)
    mode = "Joint" if arm in ("AFS-Host","Joint") else "S0"
    stats = recount(path,dict(info,arm=mode),jobs,BudgetRates(PARENT/scene,freeze["beta"]))
    require(stats["job_rounds"]==counts["slot_job_rounds"] and
            (group=="B" or not stats["fallback_gpu_rounds"]) and
            (mode=="Joint" or not stats["nondefault_decisions"]),"Execution accounting")
    return dict(counts,**stats)
