"""Independent Task 4.3 check from signed jobs, source rows and physical slot changes.

No results or candidate choices from the Task 4.3 analysis or release scorer are used
to reconstruct the estimates. The CLI writes a separate verification.json.
"""
import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
import gzip
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import median

import numpy as np

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_9_slots import LIMITS, RESTART, unique
from task4_0_verify import check, draws, indexed, METRICS, resample, stats, table
import task4_3_matrix as m


ARMS = ("dynamic","release","joint")
DESIGN = {"dev": (4301,4,320), "test": (4601,8,320), "short": (4701,3,160)}
TARGETS = (20,25,30)
INPUTS = ("job","arrive_round","batch","input_iter","model_key","family","requested_gpus",
          "reference_device_key","reference_source","reference_seconds","k_samples_per_s","template")
COUNTERS = ("slot_decisions","slot_gpu_rounds","slot_searches","slot_rhd_iterations","slot_restart_commits",
            "slot_charge_s","slot_reconfig_s","slot_reconfigs","release_trials","release_commits",
            "release_cards","release_replace","release_fallback","release_preview_rejected",
            "release_time_rejected","release_infeasible","release_budget_spent")


def source_jobs(rows, labels, data, nodes, rounds):
    """Derive ordered aliases, iteration counts and the quantized arrival clock from the CSV."""
    require(len(rows)==len(data)==len(labels)>0 and {r["job_id"] for r in rows}==set(labels),
            "Missing, duplicate or unlabelled source")
    origin = int(rows[0]["submission_time"])
    require(origin>0, "Zero submission origin invokes wall time in Arena")
    widths = dict(nodes.values())
    for i,(job,src) in enumerate(zip(data,rows,strict=True),1):
        gpu = src["gpu_type"]
        cards = int(src["num_gpu"])
        k = max(1,cards//widths[gpu])
        t = int(src["submission_time"])
        require(job["job"]==f"job_{i:03}" and origin<=t<=origin+300*rounds and
                job["arrive_round"]==max(0,(t-origin-1)//300) and
                job["template"]==labels[src["job_id"]] and job["batch"]==int(src["batch_size"]) and
                job["model_key"]==src["model_name"].replace("__","_")+"_"+src["batch_size"] and
                job["requested_gpus"]==cards and job["reference_device_key"]==f"{k}_{gpu}_{k}_n_{cards//k}_d"
                and 5*job["input_iter"]==int(src["num_iteration"]), "Source to job mismatch")
        now = origin+300*job["arrive_round"]
        require(job["remaining_iterations"]==job["debt_s"]==0 and job["input_iter"]>0
                and 0<=job["start_time_s"]-now<=job["queue_s"]<job["jct_s"] and
                job["completion_time_s"]-now==job["jct_s"] and job["jct_s"]%300==0,
                "Unfinished job or invalid JCT clock")
    return origin


def release_block(counts, phase, moves, waiting, old, new, nodes):
    """A release is an intermediate action. Separately count end-of-round halvings."""
    require(phase["commits"]<=phase["resets"]<=100 and
            phase["searches"]>=phase["commits"]+len(moves), "Unfunded restart")
    counts["restart_searches"] += phase["searches"]
    counts["restart_rhd_iterations"] += phase["iterations"]
    counts["slot_restart_commits"] += phase["commits"]
    used = set()
    step = 0
    for x in moves:
        a,b = x["donor"], x["receiver"]
        require(step<x["step"]<=phase["commits"] and a in old and b in waiting
                and a in new and b in new and not used.intersection((a,b)), "Invalid release actors or step")
        step = x["step"]
        used.update((a,b))
        n,w,q = x["cards"],x["width"],x["request"]
        require(n in (1,2,4,8) and w in (1,2,4) and q in (1,2,4,8,16) and w<=q and
                0<=x["idle"]<w<=x["idle"]+n and x["source_gpu"] in {g for g,_ in nodes.values()}
                and x["depth"]==(q//w).bit_length()+int(x["source_gpu"]!=x["gpu"])<=3 and
                2*n+x["idle"]<=sum(k for g,k in nodes.values() if g==x["gpu"]), "Invalid release width")
        debit = x["budget_before"]-x["budget_after"]
        require(x["budget_before"]==4096 and x["local_budget"]==256 and
                0<=debit<=min(256,phase["peak_iterations"],phase["peak_pass_debit"]), "Migration overrun")
        require((x["kind"]=="fallback" and x["native_changes"]==0 and x["receiver_saved_s"]==300) or
                (x["kind"]=="replace" and x["native_changes"]>0), "Incorrect release category")
        require(isfinite(x["gain"]) and x["gain"]>1e-12 and isfinite(x["saved_s"]) and x["saved_s"]>1e-9
                and isclose(x["saved_s"],fsum(x[k+"_saved_s"] for k in ("receiver","donor","others")),
                            abs_tol=1e-8), "Invalid projected improvement")
        counts["release_commits"] += 1
        counts["release_"+x["kind"]] += 1
        counts["release_cards"] += n
        counts["release_budget_spent"] += debit
        counts["donor_net_smaller"] += int(new[a]<old[a])
        counts["donor_net_halved"] += int(2*new[a]==old[a])
        counts["donor_net_cards_freed"] += old[a]-new[a]
        counts["receiver_final_width"] += int(w==new[b])


def physical(decisions, rows, nodes, bridge, enabled):
    """Integrate the slot owners between consecutive events, including all intervening quiet rounds."""
    jobs = {j["job"]:j for j in rows}
    arrive, finish, moves = defaultdict(set), defaultdict(set), defaultdict(list)
    for uid,j in jobs.items():
        start = j["arrive_round"]
        arrive[start].add(uid)
        finish[start+j["jct_s"]//300].add(uid)
    for x in bridge.get("releases",[]):
        moves[x["round"]].append(x)
    slots = {name:[""]*size for name,(_,size) in nodes.items()}
    active, pending, started = set(),set(),{}
    durations, changes, cnt = Counter(),Counter(),Counter()
    previous = 0
    owners = Counter()
    for decision,t in zip_longest(decisions,sorted(arrive.keys()|finish.keys())):
        require(decision is not None and t is not None and decision["round"]==t
                and decision["before"]==slots and decision["limits"]==LIMITS, "Broken decision sequence")
        for uid,width in owners.items():
            durations[uid] += t-previous
            cnt["slot_gpu_rounds"] += (t-previous)*width
        active.difference_update(finish[t])
        active.update(arrive[t])
        before, slots, previous = slots,decision["after"],t
        require(slots.keys()==nodes.keys() and all(len(slots[n])==nodes[n][1] for n in nodes),
                "Changed cluster")
        old,owners = owners,Counter(j for v in slots.values() for j in v if j)
        require(owners.keys()<=active, "Unsubmitted or completed slot owner")
        changed = {j for node,row in slots.items() for i,j in enumerate(row) if j and before[node][i]!=j}
        require(sorted(changed)==decision["changed"], "Different physical slot charges")
        for j in changed:
            fee = min(40,10*owners[j])
            cnt["slot_charge_s"] += fee
            changes[j] += 1
            if j in started:
                cnt["slot_reconfigs"] += 1
                cnt["slot_reconfig_s"] += fee
            started.setdefault(j,t)
        cnt["slot_decisions"] += 1
        restart = []
        for ph in decision["phases"]:
            c = Counter(ph["counts"])
            cnt["slot_searches"] += c["searches"]
            cnt["slot_rhd_iterations"] += c["iterations"]
            if ph["name"]==RESTART:
                restart.append(c)
        require(len(restart)==int(bool(finish[t])), "Restart without departure")
        if restart:
            require(len(pending & owners.keys())<=restart[0]["commits"], "Missing native restart")
            release_block(cnt,restart[0],moves.pop(t,[]),pending,old,owners,nodes)
        pending = active-owners.keys()
    require(not moves and not active and not owners and set(started)==set(jobs), "Unmatched release or drain")
    for uid,j in jobs.items():
        require(j["jct_s"]-300*durations[uid]==j["queue_s"] and j["changes"]==changes[uid] and
                j["start_time_s"]==j["completion_time_s"]-j["jct_s"]+
                300*(started[uid]-j["arrive_round"]), "Physical timing differs from job ledger")
    events = Counter(bridge.get("events",{}))
    for k in ("release_infeasible","release_preview_rejected","release_time_rejected"):
        cnt[k] = events[k]
        require(type(cnt[k]) is int and cnt[k]>=0, "Invalid rejection count")
        cnt["release_trials"] += cnt[k]
    cnt["release_trials"] += cnt["release_commits"]
    require((enabled or cnt["release_trials"]==0) and 2*cnt["release_trials"]<=cnt["restart_searches"]
            and all(events[k]==cnt[k] for k in COUNTERS if k.startswith("release_") and k!="release_budget_spent"),
            "Release trials inconsistent with native searches")
    return cnt


def contrast(row, new, ref):
    require(len(new)==len(ref)>0 and all(a["job"]==b["job"] for a,b in zip(new,ref)), "Unmatched jobs")
    a,b = stats(new),stats(ref)
    outcome = {"jobs":len(new)}
    for key in METRICS:
        x,y = a[key+"_s"],b[key+"_s"]
        outcome[key+"_s"],outcome["control_"+key+"_s"] = x,y
        outcome[key+"_saved_s"] = y-x
        outcome[key+"_gain_pct"] = 100*(y-x)/y if y else None
    total,control = [sum(j["jct_s"] for j in block) for block in (new,ref)]
    outcome.update(total=total,control_total=control,gain_pct=100*(control-total)/control,
                   saved_s=outcome["mean_jct_saved_s"],
                   no_tail_or_queue_regression=outcome["p95_jct_saved_s"]>=0 and outcome["mean_queue_saved_s"]>=0)
    for target in TARGETS:
        outcome[f"over{target}"] = 100*(control-total)>target*control
    for key,value in outcome.items():
        check(row,key,value)
    return outcome


def robustness(windows):
    """Check both aggregated wins and sensitivity to dropping a whole workload."""
    n = len(windows)
    total = sum(r["total"] for r in windows)
    base = sum(r["control_total"] for r in windows)
    omitted = [100*(1-(total-r["total"])/(base-r["control_total"])) for r in windows] if n>1 else []
    scores = [r["gain_pct"] for r in windows]
    return dict(min_mean_jct_gain_pct=min(scores),max_mean_jct_gain_pct=max(scores),
                median_window_gain_pct=median(scores),loo_min_mean_jct_gain_pct=min(omitted,default=None),
                loo_max_mean_jct_gain_pct=max(omitted,default=None))


def intervals(row, a, b):
    for key in METRICS:
        delta = b[key]-a[key]
        for suffix,sample in (("_saved_s",delta),("_gain_pct",100*delta/b[key] if np.all(b[key]) else None)):
            lo,hi = np.sort(sample)[[124,4874]] if sample is not None else (None,None)
            check(row,key+suffix+"_lo95",lo)
            check(row,key+suffix+"_hi95",hi)
            if key=="mean_jct" and suffix=="_gain_pct":
                check(row,"lo95",lo)
                check(row,"hi95",hi)
                check(row,"positive_lower95",bool(lo>0))
                for target in TARGETS:
                    check(row,f"over{target}_point_and_lower95",row[f"over{target}"]=="True" and bool(lo>target))


def all_pairs(base, plan, data, meta):
    stage,seeds,arms = plan["stage"],plan["seeds"],plan["policies"]
    summary = indexed(base/"summary.csv",("policy","control"),stage)
    pairs = indexed(base/"pairs.csv",("policy","control","seed"),stage)
    expected = {(p,"share") for p in arms[1:]} | {(p,"priority") for p in arms[2:]}
    if "noise" in arms:
        expected.add(("noise",plan["primary"]))
    require(summary.keys()==expected==set(map(tuple,meta["comparisons"])) and
            len(pairs)==len(expected)*len(seeds), "Missing or extra contrasts")
    choices = draws(len(seeds))
    windows = {p:[data[p,s] for s in seeds] for p in arms}
    pool = {p:sum(blocks,[]) for p,blocks in windows.items()}
    # Chunk the independent rank reconstruction to bound temporary CDF arrays.
    samples = {}
    for p,blocks in windows.items():
        chunks = [resample(blocks,indices) for indices in np.array_split(choices,10)]
        samples[p] = {k:np.concatenate([r[k] for r in chunks]) for k in METRICS}
    result = []
    for p,c in sorted(expected):
        row = summary[p,c]
        agg = contrast(row,pool[p],pool[c])
        intervals(row,samples[p],samples[c])
        outcomes = [contrast(pairs[p,c,str(s)],data[p,s],data[c,s]) for s in seeds]
        checks = dict(windows=len(seeds),bootstrap_draws=5000,seeds="|".join(map(str,seeds)))
        for key in METRICS:
            diffs = [r[key+"_saved_s"] for r in outcomes]
            checks[key+"_wins"] = sum(v>0 for v in diffs)
            checks[key+"_losses"] = sum(v<0 for v in diffs)
            checks[key+"_ties"] = diffs.count(0)
        checks["wins"] = checks["mean_jct_wins"]
        checks.update(robustness(outcomes))
        for target in TARGETS:
            k = f"over{target}"
            checks[k+"_hits"] = sum(x[k] for x in outcomes)
            checks[k+"_all_windows"] = all(x[k] for x in outcomes)
            checks[k+"_no_regressions"] = sum(x[k] and x["no_tail_or_queue_regression"] for x in outcomes)
        for k,v in checks.items():
            check(row,k,v)
        result.append(dict(policy=p,control=c,**agg,**checks,lo95=float(row["lo95"]),hi95=float(row["hi95"])))
    return result


def matching(row, counters):
    for key in COUNTERS:
        require(int(row[key] or "0")==counters[key], "Signed counter disagrees: "+key)


def verify_stage(base, arena, stage):
    plan = m.verify(base,arena)
    first,n,width = DESIGN[stage]
    seeds = list(range(first,first+n))
    policies = ["share","priority",*ARMS]+([] if stage=="dev" else ["noise"])
    audit,meta = read_json(base/"audit.json"),read_json(base/"analysis.json")
    paths = {c:m.folder(base,c) for c in m.cells(plan)}
    require(stage==plan["stage"]==meta["stage"] and meta["primary"]==plan["primary"]
            and seeds==plan["seeds"]==meta["seeds"] and policies==plan["policies"] and plan["jobs"]==width
            and audit["runs"]==meta["runs"]==plan["cells"]==len(paths)==n*len(policies)
            and audit["jobs"]==meta["jobs"]==width*len(paths), "Unexpected matrix")
    require(audit["complete_matrix"] and audit["budget_violations"]==audit["rate_mismatches"]==0
            and audit["freeze_sha256"]==meta["freeze_sha256"]==digest(base/"freeze.json")
            and meta["audit_sha256"]==digest(base/"audit.json")
            and meta["analyzer_sha256"]==digest(Path(__file__).with_name("task4_3_analysis.py"))
            and audit["csv_sha256"]==digest(base/"audit.csv"), "Stale verification chain")
    for name in ("summary","pairs","runs","actions"):
        require(meta["output_sha256"][name+".csv"]==digest(base/(name+".csv")), "Stale "+name)
    logs = table(base/"audit.csv")
    audit_rows = {x["run"]:x for x in logs}
    require(len(logs)==len(paths)==len(audit_rows) and
            audit_rows.keys()==audit["files"].keys()=={p.name for p in paths.values()}, "Audit coverage")
    runs = indexed(base/"runs.csv",("policy","seed"),stage)
    actions = indexed(base/"actions.csv",("policy",),stage)
    require(len(runs)==len(paths) and len(actions)==len(policies), "Invalid analysis coverage")
    matched, sources, data = {}, {}, {}
    counters = defaultdict(Counter)
    sum_rounds = 0
    for c,path in paths.items():
        pins = audit["files"][path.name]
        require({"jobs.json","run.json","metrics.json","rounds.jsonl.gz","schedule.json"}<=pins.keys()
                and all(digest(path/name)==v for name,v in pins.items()), "Changed run "+path.name)
        info,metrics = read_json(path/"run.json"),read_json(path/"metrics.json")
        require(all(info[k]==v for k,v in c._asdict().items())
                and info["freeze_sha256"]==digest(path.parent.parent/"freeze.json")
                and metrics["stop_reason"]=="drained" and metrics["submitted"]==metrics["completed"]==width,
                "Incomplete replay or run identity")
        src = m.source(base,c)
        labels,trace = read_json(src/"labels.json"),table(src/m.hold.TRACE)
        nodes = topology(src/m.hold.SPEC)
        require(sum(k for _,k in nodes.values())==128 and
                all(info[name+"_sha256"]==digest(src/file) for name,file in
                    (("trace",m.hold.TRACE),("topology",m.hold.SPEC),("labels","labels.json"))),
                "Replay does not match source")
        jobs = sorted(read_json(path/"jobs.json"),key=lambda x:x["job"])
        require(len(jobs)==width, "Unexpected job count")
        origin = source_jobs(trace,labels,jobs,nodes,info["rounds"])
        ident = (origin,info["rounds"],[tuple(j[k] for k in INPUTS) for j in jobs])
        require(matched.setdefault(c.seed,ident)==ident, "Mismatched jobs across policies")
        ids = [r["job_id"] for r in trace]
        require(sources.setdefault(c.seed,ids)==ids and
                (stage=="dev" or ids==[f"syn43-{c.seed}-{i:03}" for i in range(width)]), "Invalid raw IDs")
        enabled = False
        bridge = {}
        if c.policy=="share":
            parent = read_json(path.parent.parent/"audit.json")
            ref, = [x["artifact_sha256"] for x in parent["runs"] if x["run"]==path.name]
            slots_hash = ref["slots.jsonl.gz"]
            require(ref["schedule.json"]==pins["schedule.json"], "Changed Share timing")
        else:
            slots_hash = info["slots_sha256"]
            bridge = read_json(path/"bridge.json")
            variant = plan["primary"] if c.policy=="noise" else c.policy
            require(digest(path/"bridge.json")==info["bridge_sha256"] and bridge["arm"]==c.policy
                    and bridge.get("variant",c.policy)==variant, "Wrong policy or changed bridge")
            enabled = variant in ("release","joint")
        require(slots_hash==digest(path/"slots.jsonl.gz"), "Changed slots")
        with gzip.open(path/"slots.jsonl.gz","rb") as stream:
            cnt = physical((json.loads(line,object_pairs_hook=unique) for line in stream),jobs,nodes,bridge,enabled)
        report = runs[c.policy,str(c.seed)]
        matching(audit_rows[path.name],cnt)
        matching(report,cnt)
        counters[c.policy].update(cnt)
        for key,value in stats(jobs).items():
            check(report,key,value)
            if key in metrics:
                check(metrics,key,value)
        check(report,"rounds",metrics["rounds"])
        sum_rounds += metrics["rounds"]
        data[c.policy,c.seed] = jobs
    require(sum_rounds==audit["rounds"], "Inconsistent total replay length")
    levels = {}
    for p in policies:
        matching(actions[p,],counters[p])
        pool = [j for s in seeds for j in data[p,s]]
        levels[p] = dict(**stats(pool),total_jct_s=sum(x["jct_s"] for x in pool),
                         **{k:counters[p][k] for k in (*COUNTERS,"restart_searches","restart_rhd_iterations",
                                                        "donor_net_smaller","donor_net_halved",
                                                        "donor_net_cards_freed","receiver_final_width")})
    result = dict(stage=stage,runs=len(paths),seeds=seeds,jobs_per_policy=n*width,primary=plan["primary"],
                  audit_sha256=digest(base/"audit.json"),freeze_sha256=digest(base/"freeze.json"),
                  analysis_sha256=digest(base/"analysis.json"),policies=levels,
                  comparisons=all_pairs(base,plan,data,meta))
    return result,plan["selection"],sum(sources.values(),[])


def selected(dev):
    totals = {p:dev["policies"][p]["total_jct_s"] for p in ARMS}
    return dict(winner=min(ARMS,key=totals.get),totals=totals,jobs=dev["jobs_per_policy"],
                audit_sha256=dev["audit_sha256"],freeze_sha256=dev["freeze_sha256"])


def verify(base=m.BASE, arena=m.ARENA):
    groups = {}
    seen = set()
    for stage in DESIGN:
        batch,choice,ids = verify_stage(base if stage=="test" else base/stage,arena,stage)
        require(len(set(ids))==len(ids) and seen.isdisjoint(ids), "Repeated source identities")
        seen.update(ids)
        groups[stage] = batch
        expected = dict(winner="priority") if stage=="dev" else selected(groups["dev"])
        require(choice==expected and batch["primary"]==expected["winner"], "Selection differs from dev totals")
    return dict(complete=True,runs=sum(r["runs"] for r in groups.values()),selection=selected(groups["dev"]),
                distinct_source_ids=len(seen),groups=groups,verifier_sha256=digest(Path(__file__)),
                scope="Test and short use synthetic IDs from the same empirical distribution. "
                      "A replacement changes a viable restart. Only fallback recovers a failed fit. "
                      "Donor and receiver final counts compare physical event boundaries, including later actions. "
                      "Restart searches include failed and discarded candidates.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    args = p.parse_args()
    base = args.base.resolve()
    result = verify(base,args.arena.resolve())
    write_json(base/"verification.json",result)
    print("Independent verification passed",result["runs"],"runs. Development winner",result["selection"]["winner"])
