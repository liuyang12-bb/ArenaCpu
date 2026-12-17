"""Read-only replay checks for Task 4.20's realized switching costs.

Physical slot changes are independent of the AP surcharge. A first launch
pays the reference startup cost. A running job pays the scaled reacquisition
cost only on newly owned slots. When two consecutive explicit plans differ,
the AP floor tops up that charge, including on a shrink without new slots.
The charge and the next remaining-work record are checked separately.
"""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from task2_8_prepare import digest, read_json
from task2_9_analyze import topology
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_7_audit import check_jobs, primary
from task3_9_slots import occupancy, unique, PERIOD
from task4_5_audit import LaunchAudit
from task4_6_audit import nominal, available
from task4_9_audit import PATCH_LOCK
from task4_13_verify import tables
import task4_15_audit as lp
from task4_16_audit import recount, summary
from task4_19_audit import WIDTHS, EXTRA, FIELDS as PRIOR_FIELDS, anchor
from task4_20_source import entries, SEEDS as PHILLY


COSTS = ("slot_reconfig_s", "slot_startup_s", "slot_reconfigs", "ap_extra_s",
         "ap_switches", "ap_topups", "total_charge_s")
ADDITIONAL = ("ap_extra_s", "ap_switches", "ap_topups", "ap_topups_no_slot",
              "ap_same_width", "ap_grow", "ap_shrink", "ap_opaque_transitions",
              "slot_uncharged_shrinks", "total_reconfig_s", "total_charge_s")
FIELDS = (*PRIOR_FIELDS, *ADDITIONAL)


def check_philly(seed, spec, trace, jobs):
    """Match each transformed row against the de-identified source excerpt."""
    raw = entries(seed)
    span = raw[-1]["arrival"]
    require(spec["clock"] in ("raw","x3") and spec["source_span_s"] == span, "Unknown Philly clock")
    budget = 3*128*PERIOD*1000
    length = (spec["cost_gpu_ms"]+budget-1)//budget
    for i,(item,row) in enumerate(zip(raw,trace,strict=True),1):
        j = jobs[f"job_{i:03}"]
        offset = item["arrival"]
        if span and spec["clock"] == "x3":
            offset = (offset*length*PERIOD+span-1)//span
        period_ms = round(j["reference_seconds"]*1000/j["input_iter"])
        work = max(1,(item["duration"]*1000+period_ms//2)//period_ms)
        require(j["requested_gpus"] == item["gpus"] and int(row["submission_time"]) == PERIOD+offset
                and int(row["deadline"]) == PERIOD+offset+item["duration"]
                and int(row["num_iteration"]) == 5*work, f"Philly source mapping {seed}/{i}")


def inputs(root, path, run, case, seed, arm):
    m = run.manifest
    plan = read_json(root/"protocol.json")
    cfg = plan["cases"][case]
    source = root/"inputs"/cfg["scene"]
    frozen = read_json(source/"freeze.json")
    receipt = read_json(path/"complete.json")
    files = receipt["files"]
    require(lp.REQUIRED <= files.keys() == {f.name for f in path.iterdir()
            if f.is_file() and f.name != "complete.json"} and all(digest(path/f) == v for f,v in files.items())
            and files["slots.jsonl.gz"] == m["slots_sha256"] and files["queues.json"] == m["queues_sha256"],
            "Missing or changed replay files")
    require(m["protocol_sha256"] == receipt["protocol_sha256"] == frozen["protocol_sha256"]
            == digest(root/"protocol.json") and m["freeze_sha256"] == receipt["freeze_sha256"]
            == digest(source/"freeze.json") and digest(primary.ORACLE/"gpu_rates.json")
            == frozen["oracle"]["gpu_rates_sha256"] and digest(primary.CATALOG)
            == frozen["oracle"]["catalog_sha256"] == m["catalog_sha256"], "Protocol, workload or rates changed")
    require(plan["stage"] == m["stage"] == frozen["stage"] == "task4_20"
            and [case,seed,arm] in plan["cells"] and m["group"] == "B" and m["seed"] == seed
            and m["scene"] == m["case_id"] == case and cfg["scene"] == frozen["scene"]
            and m["arm"] == m["variant"] == arm and arm in ("Joint","S0")
            and cfg["mult"] in (.5,1,2,4) and type(cfg["ap"]) is int and 0 <= cfg["ap"] <= PERIOD,
            "Unexpected replay identity or cost scenario")
    joint = arm == "Joint"
    for file, field in lp.BRIDGE.items():
        require((file in files) == (field in m) == joint and (not joint or files[file] == m[field]),
                "Incorrect LP artifacts")
    require(m["switches"] == ("GQHCA" if joint else "")
            and all(m[k] is joint for k in ("improved_gpu","active_cpu","host_aware","ap_selected","ap_forecast"))
            and m["execution_policy"] == ("active" if joint else "share")
            and m["policy"] == ("balance" if joint else "share")
            and m["queue_mode"] == ("short" if joint else "fifo")
            and m["mq_scenario"] == "balanced" and m["mq_period"] == frozen["periods"]["balanced"] == 12
            and not m["active_cache"] and not m["move_ram"] and not m["direct_only"], "Policy drift")
    require(m["loader_per_gpu"] == cfg["beta"] == frozen["beta"] and m["loader_ratio"] == cfg["beta"]/6
            and m["pool"] == frozen["pool"] and frozen["pools"][m["pool"]] == cfg["beta"]
            and m["route"] == frozen["route"] == "ends" and m["read_mapping"] == ["ends","pdt"]
            and m["eligible_layouts"] == "native" and m["ap_source"] == "estimate_ratios"
            and m["cpu"] == m["nominal_cpu"] == 6 and m["spread"] == m["skip_rounds"] == 0
            and m["ram"] == 62.5 and m["supply"] == 1 and m["overhead"] == "arena" and m["fast_quiet"]
            and run.origin == PERIOD and not run.metrics["gpu_runtime_modules"], "Physical model drift")
    key = f"m30_l3_s{seed}"
    src = source/"holdout/inputs"/key
    spec = frozen["inputs"][key]
    trace, hardware, tags = (src/k for k in ("simulate_trace_philly.csv","sim_cluster_spec.json","labels.json"))
    levels = source/"holdout/levels"/f"balanced_s{seed}.json"
    require(spec == read_json(src/"meta.json") and len(run.jobs) == spec["jobs"] == frozen["jobs"] == 320
            and spec["rounds"] == m["rounds"] and all(digest(file) == m[k+"_sha256"] == spec[k+"_sha256"]
            for k,file in (("trace",trace),("topology",hardware),("labels",tags)))
            and digest(levels) == frozen["levels"][levels.name] == m["levels_sha256"], "Input drift")
    nodes = topology(hardware)
    require(Counter(nodes.values()) == {(g,w):32//w for g,w in WIDTHS.items()}
            and m["node_cpu"] == dict.fromkeys(nodes,6), "Unexpected 128-card topology or CPU budget")
    rates = tables(source, m["freeze_sha256"], cfg["beta"])
    # Preserve original trace order, irregular arrivals and empty intervals.
    rows = primary.source_rows(trace)
    with PATCH_LOCK:
        check_jobs(run, rows, nodes, read_json(tags), rates.rates)
    if seed in PHILLY:
        check_philly(seed,spec,rows,run.jobs)
    jobs = run.jobs.values()
    counts = Counter(r["template"] for r in jobs)
    arrivals = Counter(r["arrive_round"] for r in jobs)
    cost = sum(round(r["reference_seconds"]*1000)*r["requested_gpus"] for r in jobs)
    require(counts == spec["templates"] and counts.keys() <= rates.host["templates"].keys()
            and isclose(m["sensitive_pct"],100*(1-counts["low_sensitivity"]/len(jobs)))
            and Counter(str(r["requested_gpus"]) for r in jobs) == spec["cards"]
            and [arrivals[i] for i in range(m["rounds"])] == spec["arrival_counts"]
            and all(r["reference_source"] == "requested_official_exact" for r in jobs)
            and cost == spec["cost_gpu_ms"] and isclose(spec["realized_load"],cost/(128*300000*m["rounds"])),
            "Wrong input mix, arrivals or reference GPU work")
    ranked = sorted(run.jobs, key=lambda j:sha256(f"arena-mq-45/{seed}/{j}".encode()).digest())
    initial = {j:1+(i>=106)+(i>=214) for i,j in enumerate(ranked)}
    require(read_json(levels) == initial, "Wrong initial queue ranks")
    seconds = {j:nominal(r,rates.rates,rates.host,True) for j,r in run.jobs.items()}
    queue = LaunchAudit(run.jobs,initial,12,m["queue_mode"],seconds,read_json(path/"queues.json"))
    return cfg,nodes,rates,queue


def charge(cfg, stats, acquired, n, plan, prior):
    """Account in seconds per job, not GPU-seconds. None is an opaque plan."""
    base = min(10*n,40)
    stats["slot_charges"] += acquired
    if prior is None:
        require(acquired, "Uncharged initial allocation")
        stats["slot_startups"] += 1
        stats["slot_startup_s"] += base
        return base
    width, old = prior
    fee = base*cfg["mult"] if acquired else 0
    stats["slot_reconfigs"] += acquired
    stats["slot_reconfig_s"] += fee
    stats["slot_uncharged_shrinks"] += not acquired and n < width
    if plan == old:
        return fee
    if plan is None or old is None:
        stats["ap_opaque_transitions"] += 1
        return fee
    stats["ap_switches"] += 1
    stats["ap_grow" if n > width else "ap_shrink" if n < width else "ap_same_width"] += 1
    extra = max(0,cfg["ap"]-fee)
    stats["ap_extra_s"] += extra
    stats["ap_topups"] += extra > 0
    stats["ap_topups_no_slot"] += extra > 0 and not acquired
    return fee+extra


def slots_and_work(path, run, cfg, nodes, queue):
    """Reconstruct slot owners and work from events, without assuming the legacy fee."""
    jobs, m = run.jobs, run.manifest
    arrivals = defaultdict(set)
    for j,r in jobs.items():
        arrivals[r["arrive_round"]].add(j)
    remaining = {j:float(r["input_iter"]) for j,r in jobs.items()}
    stats, changes, waits = Counter(), Counter(), Counter()
    starts, previous = {}, {}
    waiting, ended = set(), set()
    table = {n:[""]*width for n,(_,width) in nodes.items()}
    layout = {}
    last = max(m["rounds"]-1, max((r["completion_time_s"]-run.origin)//PERIOD for r in jobs.values()))
    with gzip.open(path/"rounds.jsonl.gz","rb") as ledger, gzip.open(path/"slots.jsonl.gz","rb") as events:
        for tick in range(last+1):
            label = f"{path.name} round {tick}: "
            now = run.origin+tick*PERIOD
            row = json.loads(next(ledger,b"{}"), object_pairs_hook=unique)
            require(row.get("round") == tick and row["interval_start_s"] == now, label+"clock")
            running = {e["job"] for e in row["running"]}
            pending = set(row["pending"])
            ready = arrivals[tick]
            require(len(running) == len(row["running"]) and len(pending) == len(row["pending"])
                    and running.isdisjoint(pending)
                    and running|pending == (layout.keys()-ended)|waiting|ready, label+"active jobs")
            acquired = set()
            if ready or ended:
                d = json.loads(next(events,b"{}"), object_pairs_hook=unique)
                require(d.get("round") == tick and d["before"] == table, label+"slot continuity")
                partial = {j for j,loc in layout.items() if j not in ended and len(loc)>1
                           and any(w < nodes[n][1] for n,w in loc.items())}
                queue(d,ready,ended,waiting,running,pending,partial,stats,label)
                layout = occupancy(d["after"],nodes,label)
                acquired = {j for n,row_after in d["after"].items()
                            for j,k in zip(row_after,table[n],strict=True) if j and j!=k}
                require(d["changed"] == sorted(acquired), label+"physical slot additions")
                table = d["after"]
                stats["slot_decisions"] += 1
            else:
                stats["slot_quiet_rounds"] += 1
            require(layout.keys() == running, label+"physical owners")
            waiting, ended, current = pending, set(), {}
            waits.update(waiting)
            changes.update(acquired)
            for e in row["running"]:
                j = e["job"]
                loc, job = layout[j], jobs[j]
                n = sum(loc.values())
                require(n in (1,2,4,8,16) and len(set(loc.values())) == 1
                        and len(loc) == len(e["nodes"]) and {a:w for a,w,c,r in e["nodes"]} == loc
                        and all(nodes[a][0] == e["gpu"] and type(w) is int for a,w,c,r in e["nodes"])
                        and e["changed"] is (j in acquired), label+j+" physical placement")
                fee = charge(cfg,stats,j in acquired,n,e["ap"],previous.get(j))
                require(type(e["charge_s"]) in (int,float) and e["charge_s"] == fee,
                        label+j+" wrong startup, reconfiguration or AP charge")
                starts.setdefault(j,now)
                current[j] = n,e["ap"]
                stats["total_charge_s"] += fee
                stats["slot_gpu_rounds"] += n
                stats["slot_job_rounds"] += 1
                rate = e["effective_samples_per_s"]/job["batch"]
                require(isfinite(rate) and rate > 0 and isclose(e["remaining_iterations"],remaining[j],
                        rel_tol=1e-12,abs_tol=1e-8), label+j+" work ledger")
                remaining[j] -= rate*(PERIOD-fee)
                if remaining[j] < 1e-7:
                    require(job["completion_time_s"] == now+PERIOD, label+j+" completion clock")
                    ended.add(j)
            previous = current
        require(not ledger.readline() and not events.readline() and not (ended or waiting or layout)
                and starts.keys() == jobs.keys(), "Missing drain or trailing ledger")
    queue.finish(stats,run.origin)
    for j,r in jobs.items():
        require(changes[j] == r["changes"] and r["start_time_s"] == starts[j] and r["queue_s"] == PERIOD*waits[j]
                and r["debt_s"] == r["remaining_iterations"] == 0, j+" job charges or waits")
    stats["slot_charge_s"] = stats["slot_startup_s"]+stats["slot_reconfig_s"]
    stats["total_reconfig_s"] = stats["slot_reconfig_s"]+stats["ap_extra_s"]
    require(stats["slot_quiet_rounds"] == m["quiet_rounds"] and stats["slot_swap_skips"] == m["swap_exceptions"]
            and stats["slot_charges"] == stats["slot_reconfigs"]+len(jobs)
            and stats["total_charge_s"] == stats["slot_charge_s"]+stats["ap_extra_s"]
            and m["realized_cost"] == {k:stats[k] for k in COSTS}, "Incorrect fee or schedule accounting")
    return stats


def audit(root, case, seed, arm):
    """Return flat replay counts. Keep AP top-ups separate from slot fees."""
    root = Path(root).resolve()
    path = root/"runs"/f"{case}_B_{seed}_{arm}"
    marker = path/"complete.json"
    original = digest(marker)
    run = load_run(path)
    cfg,nodes,rates,queue = inputs(root,path,run,case,seed,arm)
    checks = slots_and_work(path,run,cfg,nodes,queue)
    stats = recount(path,run,nodes,run.manifest["node_cpu"],rates,checks)
    summary(path,run,stats,checks)
    if arm == "Joint":
        lp.targets(path,run.manifest,run.jobs,nodes,rates,available(rates.rates,False),checks,stats)
    if case == "mix1":
        require((cfg["mult"],cfg["ap"],cfg["beta"]) == (1,0,.25), "Changed reference condition")
        stats["core6_matched_jobs"] = anchor(run,seed,arm)
    for k in (*EXTRA,*ADDITIONAL):
        stats[k] = checks[k]
    require(digest(marker) == original and all(int(stats[k]) == stats[k] >= 0 for k in FIELDS),
            "Changed completion marker or invalid counts")
    return {k:int(stats[k]) for k in FIELDS}
