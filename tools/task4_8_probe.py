"""Task 4.8B. One-event counterfactuals from S4. Does not execute a different policy."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache, partial
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "results/task4_8"
CPU = ROOT / "data/arena/task2_9/host_profiles.json"
OPT = ROOT / "data/arena/optimal_records.csv"
EST = HOME / "catalog/strict_candidates.csv"
GRID = HOME / "grid/pairs.csv"
MODELS = ("moe_690M_256", "wide_resnet_500M_256", "bert_760M_128")
CAP = {"a40": 2, "a10": 2, "v100": 16, "a100": 4}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(p, data):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


@lru_cache(maxsize=1)
def catalog():
    strict = read(EST.parent/"summary.json")
    lf = EST.read_text(encoding="utf-8").encode()
    require(hashlib.sha256(lf).hexdigest() == strict["table_sha256_lf"][EST.name], "Candidate file changed")
    options, opt = defaultdict(lambda: defaultdict(dict)), {}
    for r in rows(EST):
        if r["model_key"] not in MODELS or r["complete_degree_set"] != "True":
            continue
        g = r["gpu_type"]
        if not (r["strict_dp_available"] == r["strict_multi"] == "True" and g in CAP
                and int(r["gpus_per_host"]) <= CAP[g]):
            continue
        p = tuple(int(r[k]) for k in ("pp", "dp", "mp"))
        key = r["model_key"], g, int(r["num_gpus"])
        plans = options[key][int(r["num_hosts"])]
        require(p not in plans and math.prod(p) == key[-1], key)
        plans[p] = float(r["throughput_samples_per_s"])
    for r in rows(OPT):
        if r["status"] == "ok" and 0 < float(r["iteration_time_s"]) <= 300:
            opt[r["model_key"], r["gpu_type"], int(r["num_gpus"]), int(r["num_hosts"])] = float(r["throughput_samples_per_s"])
    pairs = {k: dict(v) for k, v in options.items() if len(v) >= 2}
    checks = {(r["model"], r["gpu"], int(r["cards"])):r for r in rows(GRID) if r["scope"]=="unique"}
    require(set(pairs) == set(checks) and len(pairs) == 9, "Strict grid mismatch")
    for key, groups in pairs.items():
        m, g, n = key
        require(g in ("a40", "a10") and set(groups) == {n//2,n}
                and set(groups[n//2]) == set(groups[n]), key)
        for h, tag in [(n//2,"compact"),(n,"spread")]:
            require(math.isclose(max(groups[h].values()),float(checks[key][tag+"_peak"])),key)
    return pairs, opt, read(CPU)


@lru_cache(maxsize=512)
def response(t, cores, ram):
    cat = catalog()[2]
    i = bisect_right(cat["cpu_per_gpu"], cores+1e-9)-1
    j = bisect_right(cat["ram_gb_per_gpu"], ram+1e-9)-1
    require(i>=0 and j>=0, "Out of CPU/cache table")
    return cat["templates"][t]["fractions"][i][j]


def code(p):
    return "/".join(map(str, p))


def compare(layouts, factors, n, work):
    # Ascending hosts and PP,DP,MP tie order. Fixed p always falls in the other plan set.
    plans = [(h,p,g) for h in sorted(layouts) for p,g in sorted(layouts[h].items())]
    fastest = [max((u for u in plans if u[0]==h), key=lambda u:u[2]) for h in sorted(layouts)]
    def rate(u):
        return u[2]*factors[u[0]]
    base = max(plans, key=lambda u:u[2])
    opt = max(plans, key=rate)
    ordered = max(fastest, key=rate)
    require(opt == ordered, "A separable host response changed AP ranking within a layout")
    fixed = max((u for u in plans if u[1]==base[1]),key=rate)
    dp = max((u for u in plans if u[1]==(1,n,1)),key=rate)
    v0,vf,vd,v1 = map(rate, (base,fixed,dp,opt))
    require(v1>=vf>=v0 and v1>=vd, "Invalid action ordering")
    cost = min(n*10, 40)
    horizon = 300-cost
    return dict(gpu_hosts=base[0], gpu_plan=code(base[1]), chosen_hosts=opt[0], chosen_plan=code(opt[1]),
                fixed_hosts=fixed[0], dp_hosts=dp[0], layout_change=int(opt[0]!=base[0]),
                ap_change=int(opt[1]!=base[1]), base_rate=v0, fixed_rate=vf, dp_rate=vd, joint_rate=v1,
                rate_gain_pct=(v1/v0-1)*100, time_reduction_pct=(1-v0/v1)*100,
                ap_time_pct=(1-vf/v1)*100, dp_time_pct=(1-vd/v1)*100,
                gpu_work_s=work/v0, fixed_work_s=work/vf, dp_work_s=work/vd, joint_work_s=work/v1,
                saved_s=work*(1/v0-1/v1), ap_saved_s=work*(1/vf-1/v1),
                within_first_slot_s=min(work/v0,horizon)-min(work/v1,horizon),
                progress_gain_fraction=(min(horizon*v1,work)-min(horizon*v0,work))/work,
                completes_earlier_slot=int(horizon*v0<work<=horizon*v1))


def probe(e,j,used,pool,meta):
    g = e["gpu"]
    n = sum(k for _, k, *_ in e["nodes"])
    key = j["model_key"],g,n
    groups, optimal, _ = catalog()
    if key not in groups:
        return []
    original = {node:k for node,k,*_ in e["nodes"]}
    before = Counter(used)
    before.subtract(original)
    # On a two-card node the only attainable shapes are 2 cards/node or 1 card/node.
    # For a spread job S4 reverts to sharing on every touched node. Picking emptiest
    # nodes maximises its minimum per-card quota. No incumbent GPU is displaced.
    eligible = sorted((before[node],node) for node in pool[g] if before[node]<2)
    empty = sum(k==0 for k,node in eligible)
    free = sum(2-k for k,node in eligible)
    compact, spread = n//2,n
    possible = {h:groups[key][h] for h in (compact,spread)
                if (empty>=compact if h==compact else len(eligible)>=spread)}
    require(len(original) in possible, f"Recorded layout not reproducible: {e}")
    paired = len(possible)==2
    free_both = empty>=spread
    t = j["template"]
    work = e["remaining_iterations"]*j["batch"]
    require(work>0, "No remaining work")
    records = []
    for cache in ("shared","fixed62"):
        factors = {}
        for h in possible:
            local = n//h
            quotas = [2/(busy+local) for busy,node in eligible[:h]]
            require(all(busy+local<=2 for busy,node in eligible[:h]), "GPU overflow")
            factors[h] = min(response(t,6*q,62.5*(q if cache=="shared" else 1)) for q in quotas)
        r = compare(possible, factors, n, work)
        h0,h1 = r["gpu_hosts"],r["chosen_hosts"]
        if r["layout_change"]:
            require(paired and free_both and (h0,h1)==(compact,spread), "Non-idle switch")
            require(all(busy==0 for busy,node in eligible[:spread]), "Would affect a colocated job")
        opt_base = opt_choice = opt_gain = ""
        if paired and all((*key,h) in optimal for h in possible):
            opt_base = max(possible,key=lambda h:optimal[(*key,h)])
            opt_choice = max(possible,key=lambda h:optimal[(*key,h)]*factors[h])
            opt_gain = 100*(1-optimal[(*key,opt_base)]*factors[opt_base] /
                              (optimal[(*key,opt_choice)]*factors[opt_choice]))
        eout = dict(**meta, job=e["job"], model=key[0], template=t, gpu=g, cards=n,
                    actual_hosts=len(original), work_samples=work, cache=cache,
                    paired=int(paired), spread_all_idle=int(free_both),
                    available_cards=free, idle_nodes_after_release=empty,
                    other_jobs_on_spread=sum(busy>0 for busy,node in eligible[:spread]) if spread in possible else "",
                    compact_F=factors.get(compact,""), spread_F=factors.get(spread,""),
                    **r, extra_cores=(h1-h0)*12, extra_full_nodes=h1-h0,
                    opt_gpu_hosts=opt_base, opt_cpu_hosts=opt_choice, opt_time_pct=opt_gain)
        records.append(eout)
    return records


def extract(args, base):
    row,pins = args
    name = row["run"]
    d = base/"runs"/name
    src = base/"holdout"/"inputs"/("m30_l3_s"+row["seed"])
    for f in ("rounds.jsonl.gz","jobs.json","run.json"):
        require(digest(d/f) == pins[f], name)
    run = read(d/"run.json")
    require(run["active_cpu"] and run["host_aware"] and not run["active_cache"] and
            run["catalog_sha256"] == digest(CPU) and run["topology_sha256"] == digest(src/"sim_cluster_spec.json"),name)
    topology, = read(src/"sim_cluster_spec.json")
    pool = defaultdict(list)
    nodes = [g for g,v in topology.items() for _ in range(v["node_num"])]
    for i,g in enumerate(nodes,1):
        pool[g].append(f"node_{i:02}")
    jobs = {j["job"]:j for j in read(d/"jobs.json")}
    visited, out, counts = set(), [], Counter()
    origin = dict(group=row["group"],scenario=row["scenario"],seed=int(row["seed"]))
    with gzip.open(d/"rounds.jsonl.gz","rb") as f:
        for raw in f:
            rr = json.loads(raw)
            used = Counter()
            for e in rr["running"]:
                for node,width,*_ in e["nodes"]:
                    require(node in pool[e["gpu"]], "Topology mismatch")
                    used[node]+=width
            simultaneously = Counter()
            for e in rr["running"]:
                u,g = e["job"],e["gpu"]
                j = jobs[u]
                t = j["template"]
                w = CAP[g]
                nodes = e["nodes"]
                ratio = min(response(t,c/k,m/k) for _,k,c,m in nodes)
                share = min(response(t,6*w/used[node],62.5*w/used[node]) for node,*_ in nodes)
                require(math.isclose(ratio*e["gpu_samples_per_s"],e["effective_samples_per_s"],rel_tol=1e-8),name)
                changed = any(abs(c/k-6*w/used[node])>1e-8 for node,k,c,m in nodes)
                require(all(abs(m/k-62.5*w/used[node])<1e-8 for node,k,c,m in nodes),"Moved cache")
                n = sum(k for node,k,c,m in nodes)
                if changed:
                    counts["cpu_changed"]+=1
                    counts["cpu_faster"]+=int(ratio>share+1e-8)
                    counts["cpu_slower"]+=int(ratio<share-1e-8)
                    if (j["model_key"],g,n) in catalog()[0]:
                        counts["paired_support_cpu_changed"]+=1
                if u in visited and not e["changed"]:
                    continue
                kind = "restart" if u in visited else "start"
                require(e["changed"],name)
                visited.add(u)
                counts[kind]+=1
                counts[kind+"_pending"]+=int(bool(rr["pending"]))
                meta = dict(**origin,kind=kind,tick=rr["round"],pending=len(rr["pending"]))
                results = probe(e,j,used,pool,meta)
                if results:
                    counts[kind+"_supported"]+=1
                    for r in results:
                        if kind=="start" and r["layout_change"]:
                            require(r["actual_hosts"] == r["gpu_hosts"], "Cannot sum hypothetical placements")
                            simultaneously[g,r["cache"]]+=r["extra_full_nodes"]
                    out.extend(results)
            for (g,mode),extra in simultaneously.items():
                counts["simultaneous_checks"]+=1
                counts["overlap_conflicts"]+=int(extra>sum(used[node]==0 for node in pool[g]))
    require(len(visited)==counts["start"]==len(jobs)==320 and counts["cpu_changed"]==int(row["cpu_changed_job_rounds"]), name)
    return dict(**origin, **{k: counts[k] for k in ("start","start_pending","start_supported","restart","restart_pending",
                "restart_supported","cpu_changed","cpu_faster","cpu_slower","paired_support_cpu_changed",
                "simultaneous_checks","overlap_conflicts")}), out


def main(base, dest, workers):
    review = read(base/"audit.json")
    src = base/"audit.csv"
    require(review["complete_matrix"] and review["csv_sha256"]==digest(src)
            and review["freeze_sha256"]==digest(base/"freeze.json"), "Missing S4 audit")
    data = rows(src)
    require(len(data)==len(review["files"])==48, "Partial results")
    todo = [(r,review["files"][r["run"]]) for r in data]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(partial(extract,base=base),todo))
    totals = [s for s,events in results]
    events = [e for s,part in results for e in part]
    require(len(events)==2*sum(r["start_supported"]+r["restart_supported"] for r in totals), "Missing probes")
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/"events.csv",events)
    write(dest/"exposure.csv",totals)
    audit = dict(runs=len(data), audit_sha256=digest(base/"audit.json"), script_sha256=digest(Path(__file__)),
                 grid_sha256=digest(GRID), optimal_sha256=digest(OPT), estimates_sha256=digest(EST),
                 catalog_sha256=digest(CPU), outputs={k:digest(dest/k) for k in ["events.csv","exposure.csv"]})
    (dest/"probes.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print("Checked",len(events)//2,"strictly supported events on",len(totals),"S4 replays")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path,default=HOME/"background")
    p.add_argument("--out", type=Path,default=HOME/"probe")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    main(a.base,a.out,a.workers)
