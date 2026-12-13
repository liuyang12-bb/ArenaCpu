"""Derive Task 2.7 node demand from validated placement and explicit data deployment assumptions."""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.task2_7_validate import snapshots, read, write, OUT

DATA = ROOT/"data/arena"
CPU = ROOT/"data/cpu_benchmark"
RHO = (0.7, 0.8, 0.9)
K = (1, 2, 4, 8, 16)
SCENARIOS = ("A_independent", "B_node_shared", "C_centralized")
SHORT = CPU/"processed/summary.json"
WARM = CPU/"224x224/processed/warm_summary.json"
MODELS = ("wide_resnet", "bert", "moe")
RAW_INFO = (OUT/"crius_2000_instrumented")


def config(rows, **criteria):
    found = [r for r in rows if all(r[k]==v for k,v in criteria.items())]
    if len(found) != 1:
        raise ValueError(f"Expected unique CPU profile for {criteria}")
    return found[0]


def profiles(warm=WARM, short=SHORT):
    w = read(warm)["configs"]
    g = read(short)["configs"]
    core_set = (1, 2, 4, 8)
    image = [config(w, cores=c, workers={1:1,2:2,4:2,8:8}[c], batch=256, prefetch=2) for c in core_set]
    text = [config(g, scenario="gpt_preprocessed", affinity_kind="physical", num_workers=c, cpu_cores=c,
                   batch_size=8, sequence_length=1024, prefetch_factor=2) for c in core_set]
    jpeg_cost = image[2]
    text_cost = config(g, scenario="gpt_preprocessed", affinity_kind="physical", num_workers=2, cpu_cores=4,
                       batch_size=8, sequence_length=1024, prefetch_factor=2)
    g_curve = [(r["cpu_cores"], r["stats"]["tokens_per_second"]["mean"]) for r in text]
    j_curve = [(r["cores"], r["stats"]["images_per_second"]["mean"]) for r in image]
    token_semantics = ("Official BERT/MoE sequence length 1024 and synthetic all-ones attention mask in "
                       "prepare_state_and_batch; each synthetic sequence has 1024 active token positions.")
    return {"wide_resnet": {"pipeline": "full_size_imagenette_224_warm", "input_unit": "images",
                            "units_per_gpu_sample": 1, "unit_definition": "single RGB image per synthetic job sample",
                            "cost": jpeg_cost["stats"]["cpu_seconds_per_image"]["mean"], "level": "measured_cpu_pipeline",
                            "cost_profile": jpeg_cost["config_id"], "curve": j_curve,
                            "curve_ids": [r["config_id"] for r in image]},
            **{m: {"pipeline": "GPT_preprocessed_proxy", "input_unit": "tokens",
                   "units_per_gpu_sample": 1024, "unit_definition": token_semantics,
                   "cost": text_cost["stats"]["cpu_seconds_per_token"]["mean"], "level": "proxy",
                   "cost_profile": text_cost["config_id"], "curve": g_curve,
                   "curve_ids": [r["config_id"] for r in text]} for m in ("bert","moe")}}


def split_weights(placement, scenario):
    """A/B assume equal disjoint shares across the observed participating nodes."""
    nodes = sorted(placement)
    if not nodes:
        raise ValueError("A running job must have a GPU placement")
    if scenario == "C_centralized":
        return {n: float(n==nodes[0]) for n in nodes}
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    return dict.fromkeys(nodes, 1.0/len(nodes))


def interpolate(points, cores):
    """Measured-range piecewise linear interpolation without unsupported fitted tails."""
    if not math.isfinite(cores) or cores < points[0][0]-1e-12 or cores > points[-1][0]+1e-12:
        return None, "extrapolation"
    for x,y in points:
        if math.isclose(x,cores,abs_tol=1e-12):
            return y, "exact_cpu_affinity"
    for (x,a),(y,b) in zip(points,points[1:]):
        if x < cores < y:
            return a + (b-a)*(cores-x)/(y-x), "interpolation"
    raise ValueError("Non-monotonic affinity axis")


def slowdown(q, part, factor, costs, rho):
    """Combine disjoint required input shares by bottleneck rate, with missing tails."""
    demand_shares = [(node, f) for node,f in part.items() if f > 0]
    linear = max(0., 1.-min(factor[node] for node,_ in demand_shares))
    attained, tails = [], set()
    for node, f in demand_shares:
        cores = f*q*costs["cost"]/rho*factor[node]
        service, status = interpolate(costs["curve"], cores)
        if service is None:
            if not math.isfinite(cores):
                tails.add("nonfinite")
            else:
                tails.add("below" if cores < costs["curve"][0][0] else "above")
        else:
            attained.append(service/f)
    if tails:
        return linear, None, "extrapolation_"+"_and_".join(sorted(tails))
    return linear, max(0., 1.-min(q,min(attained))/q), "within_measured_core_range"


class Totals:
    def __init__(self):
        self.all = self.active = self.hot = self.incomplete = 0
        self.severity_sum = self.max_ratio = 0.
        self.bucket = Counter()

    def put(self, ratio, active, *, incomplete=False):
        self.all += 1
        if not active:
            return
        self.active += 1
        self.incomplete += int(incomplete)
        self.max_ratio = max(self.max_ratio, ratio)
        self.bucket[bucket(ratio)] += 1
        if ratio > 1.:
            self.hot += 1
            self.severity_sum += ratio-1.

    def export(self):
        return {"all_node_rounds": self.all, "active_node_rounds": self.active, "overloaded": self.hot,
                "incomplete_active_node_rounds": self.incomplete,
                "ratio_all": self.hot/self.all if self.all else None,
                "ratio_active": self.hot/self.active if self.active else None, "max_demand_supply": self.max_ratio,
                "mean_severity_when_overloaded": self.severity_sum/self.hot if self.hot else None,
                "demand_supply_log2_counts": dict(self.bucket)}


def bucket(x):
    return "zero" if x == 0 else str(math.floor(math.log2(x)))


def fmt(v):
    return format(v, ".9g") if isinstance(v, float) else v


def row(writer, value):
    writer.writerow([fmt(v) for v in value])


def csv_write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        sink = csv.writer(f)
        sink.writerow(columns)
        for r in rows:
            row(sink,r)


def stream_csv(path, columns, job_path, job_columns):
    # Write the exact requested CSV names. The Git distribution uses lossless gzip for large tables.
    files = [p.open("w", newline="", encoding="utf-8") for p in (path,job_path)]
    writers = [csv.writer(f, lineterminator="\n") for f in files]
    for w,c in zip(writers,(columns,job_columns)):
        w.writerow(c)
    return files,writers


def verified_gate():
    v = read(OUT/"instrumentation_validation.json")
    a = read(OUT/"original_validation.json")
    if not a["prefix"] or not all(a["prefix"].values()):
        raise ValueError("Task D is blocked until the native run matches the original 100-round prefix")
    if not v["matched"] or v["rounds"] != 2000 or any(v["mismatch_counts"].values()):
        raise ValueError("Task D is blocked until the two full observers agree with native Arena")


def analyze(*, smoke=False):
    if smoke:
        obs = OUT/"smoke-full-check"
        where = OUT/"smoke-analysis"
    else:
        verified_gate()
        obs, where = RAW_INFO, DATA
    where.mkdir(parents=True, exist_ok=True)
    params = profiles()
    nodes = sorted(read(obs/"node_catalog.json"), key=lambda n: (n["gpu_type"],int(n["node_id"].split("_")[-1])))
    if len(nodes) != 420 or sum(n["gpu_total"] for n in nodes) != 1280:
        raise ValueError("Unexpected Arena hardware inventory")
    by_node = {n["node_id"]: n for n in nodes}
    topology = Counter(f'{n["gpu_type"]}/{n["gpu_total"]}' for n in nodes)
    jmap = {}
    groups = defaultdict(Totals)
    job_stats = defaultdict(Counter)
    affected = defaultdict(set)
    unique_jobs = defaultdict(set)
    job_models = defaultdict(Counter)
    impacted_models = defaultdict(Counter)
    query_sources = Counter()
    hot_rounds, hot_nodes = defaultdict(set), defaultdict(set)
    peak_location = {}
    logs = defaultdict(Counter)
    scenario_by_model = defaultdict(Counter)
    nround = 3 if smoke else 2000
    heat = np.zeros((len(SCENARIOS),nround,len(nodes)), dtype=np.float32)
    node_cols = ["round_id","simulated_time","node_id","gpu_type","gpu_total","gpu_allocated","gpu_free","running_jobs",
                 "cpu_capacity_actual","cpu_supply_k1","cpu_supply_k2","cpu_supply_k4","cpu_supply_k8","cpu_supply_k16",
                 "placement_source","demand_evidence","sharing_source","unknown_gpu_job_count"]
    job_cols = ["round_id","simulated_time","node_id","job_id","model_name","model_size","global_batch_size",
                "gpus_on_node","total_job_gpus","gpu_type","parallel_configuration","proxy_plan_id",
            "job_gpu_throughput_samples_s","throughput_source","exact_optimal_iteration_seconds","input_unit","units_per_sample","job_input_rate_per_s",
                "data_pipeline","cpu_seconds_per_unit","cpu_cost_evidence","cpu_cost_profile","demand_evidence"]
    for tag in ("A","B","C"):
        node_cols += [f"{tag}_cpu_demand_raw",*(f"{tag}_cpu_required_rho{int(r*100)}" for r in RHO)]
        job_cols += [f"{tag}_input_share",f"{tag}_node_input_rate",f"{tag}_cpu_demand_raw",
                     *(f"{tag}_cpu_required_rho{int(r*100)}" for r in RHO)]
    nod_path,job_path = where/"node_round_cpu_demand.csv",where/"job_node_cpu_demand.csv"
    files,(node_out,job_out) = stream_csv(nod_path,node_cols,job_path,job_cols)
    slow_file = gzip.open(where/"job_round_slowdown_rho70.csv.gz", "wt", encoding="utf-8", newline="")
    sl = csv.writer(slow_file, lineterminator="\n")
    sl.writerow(["scenario","cpu_per_gpu","round_id","job_id","model_name","unit","gpu_input_rate",
                 "job_affected_any_gpu_node","linear_slowdown","curve_slowdown","curve_state","evidence"])
    seen = 0
    try:
        for s in snapshots(obs/"round_state.jsonl.gz"):
            t,sim = s["round_id"],s["simulated_time"]
            if t != seen:
                raise ValueError(f"Nonconsecutive observed round {t}")
            seen += 1
            jobs = {j["job_id"]:j for j in s["jobs"]}
            placed = defaultdict(dict)
            nj = defaultdict(dict)
            for n,j,g in s["allocations"]:
                if j in nj[n] or n in placed[j] or g < 1:
                    raise ValueError("Duplicate/nonpositive job-node allocation")
                placed[j][n] = g
                nj[n][j] = g
                if by_node[n]["gpu_type"] != jobs[j]["gpu_type"]:
                    raise ValueError("Job/node GPU mismatch")
            active = {n: sum(entries.values()) for n,entries in nj.items()}
            if set(placed) != set(jobs) or any(v > by_node[n]["gpu_total"] for n,v in active.items()):
                raise ValueError("Observed running resources did not reconcile with node jobs")
            demands = {a: Counter() for a in SCENARIOS}
            valid = {}
            unknown = Counter()
            for alias,j in jobs.items():
                family = j["model_name"]
                c = params.get(family)
                p = placed[alias]
                if sum(p.values()) != j["total_job_gpus"]:
                    raise ValueError("Job GPU count mismatch")
                shares = {a: split_weights(p,a) for a in SCENARIOS}
                gpu_q = j["job_gpu_throughput"]
                q = (gpu_q*c["units_per_gpu_sample"]) if c and gpu_q and gpu_q>0 else None
                unit,cost = (c["input_unit"],c["cost"]) if q is not None else (None,None)
                query_sources[j["upstream_query"].get("evidence", "unclassified")] += 1
                jmap[alias] = (family,j["model_size"],j["global_batch_size"],c)
                if q is not None:
                    valid[alias] = (family,c,q,shares)
                    job_models[family]["valid_job_rounds"] += 1
                else:
                    unknown.update(p.keys())
                    job_models[family]["unmapped_job_rounds"] += 1
                for n,g in p.items():
                    r = [t,sim,n,alias,family,j["model_size"],j["global_batch_size"],g,j["total_job_gpus"],j["gpu_type"],
                         j["parallel_configuration"],j["proxy_plan_id"],gpu_q,j["upstream_query"].get("evidence","Arena DatabaseQuerier.optimal"),
                         j["upstream_query"].get("exact_optimal_iteration_seconds"),
                         unit,c["units_per_gpu_sample"] if cost is not None else None,q,c["pipeline"] if cost else None,
                         cost,c["level"] if cost is not None else None,c["cost_profile"] if cost else None,
                         "derived_from_assumption" if cost else "missing"]
                    for a in SCENARIOS:
                        f = shares[a][n]
                        node_rate = f*q if q is not None else None
                        req = node_rate*cost if node_rate is not None else None
                        if req:
                            demands[a][n] += req
                            scenario_by_model[a,family][bucket(req)] += 1
                        r.extend([f,node_rate,req,*[req/rho if req is not None else None for rho in RHO]])
                    row(job_out,r)
            for i,node in enumerate(nodes):
                n,cap = node["node_id"],node["gpu_total"]
                r = [t,sim,n,node["gpu_type"],cap,active.get(n,0),cap-active.get(n,0),"|".join(sorted(nj[n])),
                     None,*[cap*k for k in K],"Arena observed","derived_or_proxy","assumption",unknown[n]]
                for x,a in enumerate(SCENARIOS):
                    d = demands[a][n]
                    r.extend([d,*[d/rho for rho in RHO]])
                    heat[x,t,i] = max(0.,d/RHO[0]/cap-1.)
                row(node_out,r)
            topo = [("all",len(nodes)), *topology.items()]
            for a in SCENARIOS:
                for rho in RHO:
                    for k in K:
                        key = (a,rho,k)
                        lookup = {}
                        for label,size in topo:
                            group = groups[(*key,label)]
                            # Record all inactive nodes without bloating the per-job loops.
                            group.all += size
                            lookup[label] = group
                        for n in active:
                            hn = by_node[n]
                            ratio = demands[a][n]/rho/(hn["gpu_total"]*k)
                            label = f"{hn['gpu_type']}/{hn['gpu_total']}"
                            if ratio > lookup["all"].max_ratio:
                                peak_location[key] = {"round_id": t, "node_id": n, "gpu_type": hn["gpu_type"],
                                                      "gpu_total": hn["gpu_total"], "required_cores": ratio*hn["gpu_total"]*k}
                            for g in (lookup["all"],lookup[label]):
                                g.put(ratio,True,incomplete=bool(unknown[n]))
                                g.all -= 1 # denominator already includes all nodes
                            if ratio > 1.:
                                hot_rounds[key].add(t)
                                hot_nodes[key].add(n)
                        ratios = {n: demands[a][n]/rho/(by_node[n]["gpu_total"]*k) for n in active}
                        factors = {n: 1./x if x>1. else 1. for n,x in ratios.items()}
                        counts = job_stats[key]
                        unique_jobs[key].update(valid)
                        for alias,(family,c,q,sh) in valid.items():
                            hit = any(ratios[n]>1. for n in placed[alias])
                            counts["valid_job_rounds"] += 1
                            counts["affected_job_rounds"] += int(hit)
                            model = impacted_models[(*key,family)]
                            model["valid_job_rounds"] += 1
                            model["affected_job_rounds"] += int(hit)
                            if hit:
                                affected[key].add(alias)
                            linear,curve,status = slowdown(q,sh[a],factors,c,rho)
                            counts["linear_nonzero"] += int(linear>0.)
                            counts["linear_sum"] += linear
                            counts["linear_max"] = max(counts["linear_max"],linear)
                            logs[key,"linear"][bucket(linear)] += 1
                            if curve is None:
                                counts["curve_extrapolation_missing"] += 1
                                counts[status] += 1
                                counts["affected_curve_extrapolation_missing"] += int(hit)
                            else:
                                counts["curve_valid"] += 1
                                counts["curve_nonzero"] += int(curve>0.)
                                counts["curve_sum"] += curve
                                counts["curve_max"] = max(counts["curve_max"],curve)
                                counts["affected_curve_valid"] += int(hit)
                                counts["affected_curve_nonzero"] += int(hit and curve>0.)
                                counts["affected_curve_sum"] += curve if hit else 0.
                                logs[key,"curve"][bucket(curve)] += 1
                            if rho==RHO[0]:
                                row(sl,[a,k,t,alias,family,c["input_unit"],q,hit,linear,curve,status,"derived/proxy"])
            if seen % 200 == 0:
                print(f"Analyzed {seen} validated rounds",flush=True)
    finally:
        for f in (*files,slow_file):
            f.close()
    if seen != nround:
        raise ValueError(f"Expected {nround}; processed {seen}")
    result = []
    for key,c in sorted(job_stats.items()):
        row_ = {"scenario": key[0], "rho": key[1], "cpu_per_gpu": key[2], **groups[(*key,"all")].export(),
                **dict(c), "unique_valid_jobs": len(unique_jobs[key]), "affected_jobs": len(affected[key]),
                "hot_rounds": len(hot_rounds[key]), "unique_hot_nodes": len(hot_nodes[key]),
                "peak_location": peak_location.get(key),
                "affected_job_ratio": len(affected[key])/len(unique_jobs[key]) if unique_jobs[key] else None,
                "affected_job_round_ratio": c["affected_job_rounds"]/c["valid_job_rounds"] if c["valid_job_rounds"] else None,
                "linear_mean_slowdown": c["linear_sum"]/c["valid_job_rounds"] if c["valid_job_rounds"] else None,
                "curve_mean_slowdown_valid_only": c["curve_sum"]/c["curve_valid"] if c["curve_valid"] else None,
                "affected_curve_mean_slowdown_valid_only": (c["affected_curve_sum"]/c["affected_curve_valid"]
                                                            if c["affected_curve_valid"] else None),
                "linear_slowdown_log2_counts": dict(logs[key,"linear"]),
                "curve_slowdown_log2_counts": dict(logs[key,"curve"]),
                "node_breakdown": {n:g.export() for (*v,n),g in groups.items() if tuple(v)==key and n!="all"},
                "job_model_breakdown": {m: dict(c) for (*v,m),c in impacted_models.items() if tuple(v)==key}}
        result.append(row_)
    destination = where if smoke else OUT
    write(destination/"ratio_sweep.json", {"evidence": "derived, proxy, assumption", "rounds": seen,
           "cold_cache": "unverified; unavailable", "job_models": job_models,
           "node_catalog_counts": topology, "gpu_query_job_round_sources": query_sources,
           "cpu_profiles": params, "scenarios": list(SCENARIOS), "data": result,
           "model_demand_log2_counts": {"/".join(k): v for k,v in scenario_by_model.items()}})
    csv_write(where/"job_cpu_cost_mapping.csv",
              ["job_id","model_name","model_size","global_batch","pipeline","unit","effective_units_per_gpu_sample",
               "cpu_seconds_per_unit","cost_profile","cost_evidence","unit_assumption","curve_profiles"],
              [(j,f,s,b,c["pipeline"],c["input_unit"],c["units_per_gpu_sample"],c["cost"],
                c["cost_profile"],c["level"],c["unit_definition"],"|".join(c["curve_ids"]))
                if c else (j,f,s,b,None,None,None,None,None,"missing",None,None)
                for j,(f,s,b,c) in sorted(jmap.items())])
    np.savez_compressed(destination/"severity_rho70_k1.npz", heat=heat,
                        node_ids=np.array([n["node_id"] for n in nodes]), gpu_types=np.array([n["gpu_type"] for n in nodes]))
    for p in (nod_path,job_path):
        with p.open("rb") as src, p.with_suffix(".csv.gz").open("wb") as dst:
            with gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0, compresslevel=5) as gz:
                shutil.copyfileobj(src,gz)
    print(f"Derived {len(result)} scenarios after {seen} rounds; tables written to {where}",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    args = cli.parse_args()
    analyze(smoke=args.smoke)
