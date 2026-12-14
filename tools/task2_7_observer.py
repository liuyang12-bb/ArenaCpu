"""Passive Task 2.7 Arena observer. Execute from the pinned Arena checkout via its launcher."""
import argparse
from collections import Counter
from functools import wraps
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter
from types import SimpleNamespace


def stable_json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def canonical_hash(values):
    return sha256(stable_json(sorted(values)).encode()).hexdigest()


def install(sim, out, mode, observation_file, hashes, *, profile_sources=None):
    from macro.macro_def import EMPTY_JOB_ID, IDLE_STATUS, INFEASIBLE_THR, SCHEDULING_INTERVAL
    from scheduler import Scheduler

    original_store = sim.Simulator._update_and_store_sched_metrics
    original_end = Scheduler._get_end_job_metrics
    completion = ()
    latest = {}
    capturing = False
    initialized = False
    profile_sources = profile_sources or {}

    @wraps(original_end)
    def after_end(self):
        nonlocal completion
        result = original_end(self)
        completion = tuple((job.alias, int(job.sub_time), value, makespan)
                           for job, value, makespan in zip(self.ended_job_queue, result[1], result[0]))
        return result

    Scheduler._get_end_job_metrics = after_end
    if mode == "full":
        original_perf = Scheduler._get_cluster_perf
        original_delta = Scheduler._get_delta_thr
        from db_querier import DatabaseQuerier
        original_db = DatabaseQuerier.query_db
        pending_db = []

        @wraps(original_db)
        def observe_query(self, *args, **kwargs):
            result = original_db(self, *args, **kwargs)
            if capturing:
                cfg = args[0] if args else kwargs["query_cfgs"]
                model_key = f"{cfg.model_name}_{cfg.param_num}_{cfg.batch_size}"
                gpu_key = f"{cfg.num_hosts}_{cfg.gpu_type}_{cfg.num_hosts}_n_{cfg.num_devices_per_host}_d"
                seconds = self.prof_db["optimal"].get(model_key,{}).get(gpu_key)
                exact = seconds is not None and 0 < seconds <= SCHEDULING_INTERVAL
                pending_db.append({"is_feasible": bool(result[0]), "scheduler_samples_per_second": float(result[1]),
                                   "has_prof_data": result[2] is not None, "model_key": model_key,
                                   "exact_layout_key": gpu_key, "exact_optimal_iteration_seconds": float(seconds) if exact else None,
                                   "evidence": (profile_sources.get(model_key, "official_exact") if exact
                                                else "official_querier_fallback_or_infeasible")})
            return result

        @wraps(original_delta)
        def observe_delta(self, job, *args, **kwargs):
            if capturing:
                pending_db.clear()
            result = original_delta(self, job, *args, **kwargs)
            if capturing:
                if job.uuid in latest:
                    raise ValueError("Multiple GPU throughput queries for the same running job")
                latest[job.uuid] = (None if result == INFEASIBLE_THR else float(result), tuple(pending_db))
            return result

        @wraps(original_perf)
        def observe_perf(self, *args, **kwargs):
            nonlocal capturing
            latest.clear()
            capturing = True
            try:
                return original_perf(self, *args, **kwargs)
            finally:
                capturing = False

        Scheduler._get_delta_thr = observe_delta
        Scheduler._get_cluster_perf = observe_perf
        DatabaseQuerier.query_db = observe_query

    @wraps(original_store)
    def store(self, metrics, result_dir):
        nonlocal initialized
        # Sample only after native simulation has made its decision and stored metrics.
        original_store(self, metrics, result_dir)
        start = perf_counter()
        scheduler = self.scheduler
        round_id = len(self.thr_list)-1
        pool = scheduler.resource_interface.node_pool
        jobs = {j.uuid: j for j in scheduler.running_job_queue}
        node_ids = {n.alias: n for n in pool.values()}
        if not initialized and mode == "full":
            nodes = [{"node_id": n.alias, "gpu_type": n.gpu_type, "gpu_total": n.capacity,
                      "gpu_ids": [g.alias for g in n.gpu_list], "source": "Arena simulation"} for n in pool.values()]
            (out/"node_catalog.json").write_text(json.dumps(nodes, indent=2)+"\n", encoding="utf-8")
        initialized = True
        if mode == "reference":
            # Independent reference view. Uses Job.resource_alloc, without reading the GPU owner table.
            bound = []
            for job in jobs.values():
                for nid, gids in job.resource_alloc.node_to_gpu_table.items():
                    nid_obj = pool[nid]
                    aliases = {g.uuid: g.alias for g in nid_obj.gpu_list}
                    bound.extend((nid_obj.alias, aliases[gid], job.alias) for gid in gids)
        else:
            # Instrumented view. Uses committed Node/GPU ownership after apply_sched().
            bound, placements = [], []
            for nid, node in node_ids.items():
                counts = Counter()
                for gpu in node.gpu_list:
                    owner = node.gpu_to_job_table[gpu.uuid]["used"]
                    if owner == EMPTY_JOB_ID and gpu.status == IDLE_STATUS:
                        continue
                    if owner not in jobs:
                        raise ValueError(f"Unexpected profiler/reservation slot for {nid}")
                    bound.append((nid, gpu.alias, jobs[owner].alias))
                    counts[jobs[owner].alias] += 1
                placements.extend([nid, alias, n] for alias, n in counts.items())
            gtotals = Counter()
            for _, alias, n in placements:
                gtotals[alias] += n
            jobs_rows = []
            for uid, job in jobs.items():
                if gtotals[job.alias] != job.resource_quota.gpu_num or uid not in latest:
                    raise ValueError(f"GPU quota or throughput query did not reconcile at {round_id}/{job.alias}")
                model, size = job.model_name.rsplit("__", 1)
                q, api = latest[uid]
                if len(api) != 1:
                    raise ValueError("Expected a single optimal database query in cluster throughput")
                jobs_rows.append({"job_id": job.alias, "model_name": model, "model_size": size,
                                  "global_batch_size": int(job.batch_size),
                                  "total_job_gpus": int(job.resource_quota.gpu_num),
                                  "gpu_type": job.resource_quota.gpu_type,
                                  "locality": [int(x) for x in job.resource_quota.locality],
                                  "job_gpu_throughput": q, "upstream_query": api[0],
                                  "parallel_configuration": None, "proxy_plan_id": None})
            observation_file.write(stable_json({"round_id": round_id, "simulated_time": int(scheduler.global_timer),
                                   "interval_start": int(scheduler.global_timer-SCHEDULING_INTERVAL),
                                   "jobs": jobs_rows, "allocations": sorted(placements),
                                   "source": ("Arena placement and observed queries with external profile inputs" if profile_sources
                                              else "original Arena resource placement and observed optimal throughput query")})+"\n")
        timings = [float(v) for values in scheduler.job_sched_overhead_table.values() for v in values]
        proof = {"round_id": round_id, "simulated_time": int(scheduler.global_timer),
                 "gpu_placement_sha256": canonical_hash(bound),
                 "running_aliases": sorted(j.alias for j in jobs.values()),
                 "completed": completion, "stored_throughput": float(self.thr_list[-1]),
                 "jct": list(metrics["jct_list"]), "makespan": list(metrics["makespan_list"]),
                 "sched_overhead_event_count": len(timings),
                 "sched_overhead_mean_s": sum(timings)/len(timings) if timings else None,
                 "observer_seconds": perf_counter()-start}
        hashes.write(stable_json(proof)+"\n")

    sim.Simulator._update_and_store_sched_metrics = store


def observe_cli(root, mode, logs, proofs):
    original_parse = argparse.ArgumentParser.parse_args

    @wraps(original_parse)
    def after_parse(self, *args, **kwargs):
        parsed = original_parse(self, *args, **kwargs)
        caller = sys._getframe(1).f_globals
        if Path(caller.get("__file__", "")).name == "simulator.py" and "Simulator" in caller:
            argparse.ArgumentParser.parse_args = original_parse
            install(SimpleNamespace(Simulator=caller["Simulator"]), root, mode, logs, proofs)
        return parsed

    argparse.ArgumentParser.parse_args = after_parse
    try:
        runpy.run_path("simulator.py", run_name="__main__")
    finally:
        argparse.ArgumentParser.parse_args = original_parse


if __name__ == "__main__":
    root = Path(os.environ["ARENA_TASK27_OUTPUT"])
    mode = os.environ["ARENA_TASK27_OBSERVER"]
    with gzip.open(root/"state_proofs.jsonl.gz", "wt", encoding="utf-8") as proofs:
        if mode == "full":
            with gzip.open(root/"round_state.jsonl.gz", "wt", encoding="utf-8") as log:
                observe_cli(root, mode, log, proofs)
        else:
            observe_cli(root, mode, None, proofs)
