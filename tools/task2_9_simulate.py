"""Run Arena Crius with native timing or a shared host-constrained executor."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from gzip import open as gzip_open
from itertools import count
import json
from math import ceil
import os
from pathlib import Path
from random import Random
from statistics import fmean, median
import sys
from time import perf_counter
from types import SimpleNamespace
from uuid import UUID

from task2_8_prepare import ARENA, ROOT, digest, read_json, require_checkout, write_json
from task2_8_run_arena import DB_SHA256, OFFICIAL_DB
from task2_9_profiles import CATALOG


def assign_classes(records, percent, seed):
    """Round-robin across strata while preserving the target global counts."""
    by_family_and_cards = defaultdict(list)
    for record in records.values():
        by_family_and_cards[record["family"], record["requested_gpus"]].append(record["reference_seconds"])
    duration_split = {key: median(values) for key, values in by_family_and_cards.items()}
    strata = defaultdict(list)
    for job_id, record in records.items():
        key = record["family"], record["requested_gpus"]
        strata[key + (record["reference_seconds"] > duration_split[key],)].append(job_id)
    rng = Random(seed)
    order = []
    for ids in strata.values():
        rng.shuffle(ids)
        order.extend(((index + rng.random()) / len(ids), job_id) for index, job_id in enumerate(ids))
    total = round(len(records) * percent / 100)
    for index, (_, job_id) in enumerate(sorted(order)):
        records[job_id]["template"] = (("cpu_sensitive", "cpu_cache_sensitive")[index % 2]
                                       if index < total else "low_sensitivity")


class HostModel:
    def __init__(self, catalog, policy, cpu, ram, input_map):
        self.catalog = catalog
        self.policy = policy
        self.cpu = cpu
        self.ram = ram
        self.input_map = input_map
        self.lookups = Counter()

    def node_share(self, node_cards, occupied, local_cards):
        if not 0 < local_cards <= occupied <= node_cards:
            raise ValueError("Invalid node occupancy")
        weight = local_cards if self.policy != "share" else local_cards * node_cards / occupied
        return weight * self.cpu, weight * self.ram

    def fraction(self, template, cpu_per_gpu, ram_per_gpu):
        i = bisect_right(self.catalog["cpu_per_gpu"], cpu_per_gpu + 1e-9) - 1
        j = bisect_right(self.catalog["ram_gb_per_gpu"], ram_per_gpu + 1e-9) - 1
        if i < 0 or j < 0:
            raise ValueError(f"Missing host support for {(template, cpu_per_gpu, ram_per_gpu)}")
        self.lookups["above_last_tabulated_row_or_column"] += (
            cpu_per_gpu > self.catalog["cpu_per_gpu"][-1] + 1e-9
            or ram_per_gpu > self.catalog["ram_gb_per_gpu"][-1] + 1e-9)
        self.lookups["supported"] += 1
        return self.catalog["templates"][template]["fractions"][i][j]

    def limit(self, record, allocations):
        if self.policy in ("native", "unlimited"):
            return float("inf")
        total_cards = sum(cards for _, cards, _, _ in allocations)
        ceilings = []
        for index, (_, cards, cpu, ram) in enumerate(allocations):
            if self.input_map == "central" and index:
                continue
            if self.input_map == "central":
                weight = 1
            elif self.input_map == "uniform":
                weight = 1 / len(allocations)
            else:
                weight = cards / total_cards
            if record["template"] == "legacy":
                per_node = cpu * 0.7 / self.catalog["legacy"][record["family"]]["cpu_seconds_per_sample"]
            else:
                fraction = self.fraction(record["template"], cpu / cards, ram / cards)
                per_node = record["k_samples_per_s"] * cards / record["requested_gpus"] * fraction
            ceilings.append(per_node / weight)
        return min(ceilings)


def advance(remaining, effective_rate, interval, debt):
    lost = min(interval, debt)
    remaining = max(0.0, remaining - effective_rate * (interval - lost))
    if remaining < 1e-7:
        remaining = 0.0
    return remaining, debt - lost


class Execution:
    def __init__(self, sim, host, records, interval, tune, events):
        self.scheduler = sim.scheduler
        self.host = host
        self.records = records
        self.interval = interval
        self.tune = tune
        self.events = events
        self.reschedules = set()
        self.capacity = {node_id: (node.capacity, node.alias)
                         for node_id, node in self.scheduler.resource_interface.node_pool.items()}
        self.support = Counter()
        self.choices = Counter()
        self.gpu_rounds = Counter()
        self.slow_rounds = Counter()
        self.lost_gpu_rounds = Counter()
        self.round = 0

    def install(self, native):
        scheduler = self.scheduler
        original = scheduler._get_cluster_perf
        original_end = scheduler._end_job

        def record_performance(makespan, jct, queue, new_reschedules):
            self.reschedules = set(new_reschedules)
            return original(makespan, jct, queue, new_reschedules)

        def record_completion(job):
            rec = self.records[job.uuid]
            rec.update(completion_time_s=scheduler.global_timer,
                       jct_s=scheduler.global_timer - job.sub_time,
                       queue_s=scheduler.queue_time_table[job.uuid])
            original_end(job)

        scheduler._get_cluster_perf = record_performance
        scheduler._end_job = record_completion
        if not native:
            scheduler._update_and_check_end = self.update

    @lru_cache(maxsize=None)
    def gpu_time(self, model, batch, gpu, locality):
        return self.scheduler._get_iter_time(model, batch, gpu, locality, force_opt=True)

    def snapshot(self, native):
        """Capture allocations for the interval starting at this scheduling decision."""
        scheduler = self.scheduler
        by_job = {job.uuid: job.resource_alloc.node_to_gpu_table for job in scheduler.running_job_queue}
        occupied = Counter()
        for placement in by_job.values():
            for node_id, gpu_ids in placement.items():
                occupied[node_id] += len(gpu_ids)
        if any(used > self.capacity[node_id][0] for node_id, used in occupied.items()):
            raise ValueError("GPU over-allocation")
        totals = defaultdict(lambda: [0., 0.])
        entries = []
        for job in scheduler.running_job_queue:
            rec = self.records[job.uuid]
            if rec.get("start_time_s") is None:
                rec["start_time_s"] = scheduler.global_timer - self.interval
            gpu = job.resource_quota.gpu_type
            locality = tuple(job.resource_quota.locality)
            nodes = []
            for node_id in sorted(by_job[job.uuid], key=lambda node_id: self.capacity[node_id][1]):
                count_local = len(by_job[job.uuid][node_id])
                capacity, alias = self.capacity[node_id]
                cpu, ram = self.host.node_share(capacity, occupied[node_id], count_local)
                totals[node_id][0] += cpu
                totals[node_id][1] += ram
                nodes.append((alias, count_local, cpu, ram))
            cards = sum(locality)
            if cards != sum(n[1] for n in nodes):
                raise ValueError("Inconsistent placement and GPU quota")
            # Query exactly the same GPU-only rate used by Arena's native iteration updater.
            seconds = self.gpu_time(job.model_name, job.batch_size, gpu, locality)
            if not 0 < seconds < 1e9:
                raise ValueError(f"Arena scheduled {job.alias} with an unusable iteration time")
            gpu_rate = job.batch_size / seconds
            supported = self.host.limit(rec, nodes)
            effective_rate = min(gpu_rate, supported)
            if job.uuid in self.reschedules:
                rec["changes"] += 1
                rec["debt_s"] = self.tune(cards)
            rec["rate_iterations_per_s"] = effective_rate / job.batch_size
            gpu_key = f"{len(locality)}_{gpu}_{len(locality)}_n_{locality[0]}_d"
            evidence = "exact" if (rec["model_key"], gpu_key) in self.exact else "native_fallback"
            self.support[evidence] += cards
            self.choices[gpu] += cards
            self.gpu_rounds[rec["template"]] += cards
            if effective_rate < gpu_rate - 1e-9:
                self.slow_rounds[rec["template"]] += cards
                self.lost_gpu_rounds[rec["template"]] += cards * (1 - effective_rate / gpu_rate)
            entry = {"job": job.alias, "gpu": gpu, "nodes": nodes, "gpu_samples_per_s": gpu_rate,
                     "effective_samples_per_s": effective_rate, "evidence": evidence, "changed": job.uuid in self.reschedules,
                     "remaining_iterations": job.remained_iter_num if native else rec["remaining_iterations"]}
            entries.append(entry)

        for node_id, (cpu, ram) in totals.items():
            capacity = self.capacity[node_id][0]
            if cpu > self.host.cpu * capacity + 1e-8 or ram > self.host.ram * capacity + 1e-8:
                raise ValueError("Host resource over-allocation")
        row = {"round": self.round, "interval_start_s": scheduler.global_timer - self.interval,
               "pending": [job.alias for job in scheduler.pending_job_queue], "running": entries}
        self.events.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.round += 1

    def update(self):
        scheduler = self.scheduler
        for job in list(scheduler.running_job_queue):
            rec = self.records[job.uuid]
            rec["remaining_iterations"], rec["debt_s"] = advance(
                rec["remaining_iterations"], rec["rate_iterations_per_s"], self.interval, rec["debt_s"])
            job.remained_iter_num = ceil(rec["remaining_iterations"])
            # Arena's suspension may mutate job.iter_num. The executor's ledger has the original work.
            if not rec["remaining_iterations"]:
                if scheduler.global_timer <= job.deadline:
                    scheduler.ddl_satisfied_job_num += 1
                # The native completion path resolves the ID before removal. This also registers
                # jobs that have not yet been looked up by a placement or migration operation.
                scheduler._end_job(scheduler.get_job_by_uuid(job.uuid))


def make_records(trace, scheduler, scale, catalog, percent, seed, supply, legacy):
    records = {}
    for round_index, chunk in enumerate(trace):
        for event in chunk:
            layout = scheduler._get_best_locality(event.job_gpu_num, event.job_gpu_type)
            interval = scheduler._get_iter_time(event.model_name, event.batch_size, event.job_gpu_type,
                                                layout, force_opt=True)
            model_key = f"{event.model_name.replace('__', '_')}_{event.batch_size}"
            requested_key = f"{len(layout)}_{event.job_gpu_type}_{len(layout)}_n_{layout[0]}_d"
            same_model = [r for r in catalog["optimal"] if r["model_key"] == model_key]
            source = ("requested_official_exact" if any(r["device_key"] == requested_key for r in same_model)
                      else "requested_native_fallback")
            if not 0 < interval < 1e9:
                if not same_model:
                    raise ValueError(f"No reference throughput for {model_key}")
                best = min(same_model, key=lambda r: (abs(int(r["num_gpus"]) - event.job_gpu_num),
                                                      r["iteration_seconds"], r["device_key"]))
                interval, requested_key = best["iteration_seconds"], best["device_key"]
                source = "closest_card_count_official_exact"
            work = event.iter_num // scale
            if work <= 0 or event.job_id in records:
                raise ValueError("Invalid or duplicate work")
            records[event.job_id] = {"job": event.job_alias, "arrive_round": round_index,
                                     "batch": event.batch_size, "model_key": model_key, "input_iter": work,
                                     "family": event.model_name.split("__")[0], "requested_gpus": event.job_gpu_num,
                                     "k_samples_per_s": supply * event.batch_size / interval,
                                     "reference_seconds": interval * work,
                                     "reference_device_key": requested_key, "reference_source": source,
                                     "remaining_iterations": float(work), "debt_s": 0, "changes": 0}
    assign_classes(records, percent, seed)
    if legacy or percent == 0:
        for record in records.values():
            record["template"] = "legacy"
    return records


def worker(args):
    import cvxpy  # preload as in the Task 2.8 Windows runner

    sys.path.insert(0, str(args.arena))
    import simulator
    from macro import macro_def as macro

    # Give synthetic hardware repeatable IDs without modifying Arena or the trace.
    serial = count(1)
    simulator.uuid = SimpleNamespace(uuid1=lambda: UUID(int=next(serial)))
    sim = simulator.Simulator(policy="crius", trace_type="philly", enable_alpa=True, sched_with_opt=True)
    source_trace = sim._load_trace()
    trace = source_trace[args.skip_rounds:args.skip_rounds + args.rounds]
    if len(trace) != args.rounds or not any(trace):
        raise ValueError("Invalid arrival window")
    scheduler = sim.scheduler
    scheduler.init_timer(source_trace[0][0].sub_time + args.skip_rounds * macro.SCHEDULING_INTERVAL)
    catalog = read_json(args.catalog)
    records = make_records(trace, scheduler, macro.ITER_NUM_SCALE_FACTOR_SIM, catalog, args.percent, args.seed,
                           args.supply, args.policy in ("native", "unlimited"))
    host = HostModel(catalog, args.policy, args.cpu, args.ram, args.input_map)
    is_native = args.policy == "native"

    def tune(cards):
        if is_native or args.overhead == "zero":
            return 0
        return (min(macro.RESCHED_OVERHEAD_WITH_PRUNE * cards, macro.MAX_RESCHED_OVERHEAD_WITH_PRUNE)
                + min(macro.CKPT_RESUME_OVERHEAD * cards, macro.MAX_CKPT_RESUME_OVERHEAD))

    per_round_times = []
    with gzip_open(args.out / "rounds.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as events:
        engine = Execution(sim, host, records, macro.SCHEDULING_INTERVAL, tune, events)
        engine.exact = {(r["model_key"], r["device_key"]) for r in catalog["optimal"]}
        engine.install(native=is_native)
        for index in range(len(trace) + args.max_drain_rounds):
            if index < len(trace):
                sim._submit_jobs(trace[index])
            elif not (scheduler.running_job_queue or scheduler.pending_job_queue):
                stop_reason = "drained"
                break
            elif not scheduler.running_job_queue:
                stop_reason = "pending_without_release_event"
                break
            start = perf_counter()
            scheduler.schedule()
            per_round_times.append(perf_counter() - start)
            engine.snapshot(is_native)
        else:
            stop_reason = ("drained" if all("jct_s" in work for work in records.values()) else "max_drain_rounds")

    if is_native:
        for job in scheduler.running_job_queue + scheduler.pending_job_queue:
            records[job.uuid]["remaining_iterations"] = job.remained_iter_num
        for record in records.values():
            if "jct_s" in record:
                record["remaining_iterations"] = 0.0
    jobs = list(records.values())
    finished = [r for r in jobs if "jct_s" in r]
    elapsed = sorted(r["jct_s"] for r in finished)
    gpu_modules = sorted(set(k.partition(".")[0] for k in sys.modules) & {"alpa", "cupy", "jax", "jaxlib", "ray", "torch"})
    if gpu_modules:
        raise ValueError(f"GPU runtime imports: {gpu_modules}")
    write_json(args.out / "jobs.json", jobs)
    write_json(args.out / "metrics.json", {
        "stop_reason": stop_reason, "rounds": engine.round, "submitted": len(jobs), "completed": len(finished),
        "mean_jct_s": fmean(elapsed) if elapsed else None,
        "p95_jct_s": elapsed[ceil(.95 * len(elapsed)) - 1] if elapsed else None,
        "mean_queue_s": fmean(r["queue_s"] for r in finished) if finished else None,
        "schedule_mean_wall_s": fmean(per_round_times), "schedule_total_wall_s": sum(per_round_times),
        "gpu_rounds_by_template": dict(engine.gpu_rounds), "gpu_rounds_by_gpu": dict(engine.choices),
        "gpu_rounds_by_lookup": dict(engine.support), "slowed_gpu_rounds_by_template": dict(engine.slow_rounds),
        "lost_progress_gpu_rounds_by_template": dict(engine.lost_gpu_rounds),
        "host_profile_lookups": dict(host.lookups), "gpu_runtime_modules": gpu_modules,
    })
    print(f"Task 2.9 {args.policy}: {len(finished)}/{len(jobs)} completed, {engine.round} rounds ({stop_reason})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("native", "unlimited", "prop", "share"))
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=240)
    parser.add_argument("--skip-rounds", type=int, default=0)
    parser.add_argument("--max-drain-rounds", type=int, default=4000)
    parser.add_argument("--cpu", type=float, default=6)
    parser.add_argument("--ram", type=float, default=62.5)
    parser.add_argument("--percent", type=int, choices=(0, 20, 50, 80), default=0)
    parser.add_argument("--seed", type=int, default=2901)
    parser.add_argument("--supply", type=float, default=1.10)
    parser.add_argument("--input-map", choices=("cards", "uniform", "central"), default="cards")
    parser.add_argument("--overhead", choices=("arena", "zero"), default="arena")
    args = parser.parse_args()
    if not (args.rounds > 0 and args.skip_rounds >= 0 and args.max_drain_rounds >= 0
            and args.cpu >= 1 and args.ram >= 62.5 and args.supply > 0):
        parser.error("Invalid budget, supply, or arrival window")
    args.arena, args.out, args.catalog = (p.resolve() for p in (args.arena, args.out, args.catalog))
    if digest(args.arena / OFFICIAL_DB) != DB_SHA256:
        raise ValueError("Unrecognized Arena pickle")
    if ("PYTHONHASHSEED" not in os.environ or os.environ["PYTHONHASHSEED"] != "0"):
        raise ValueError("Launch with PYTHONHASHSEED=0")
    for key in list(os.environ):
        if key.startswith("CRIUS_") or key in {"SCHED_POLICY", "DOWNGRADE_MAX_DEPTH"}:
            del os.environ[key]
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / ".matplotlib"))
    catalog = read_json(args.catalog)
    require_checkout(args.arena, catalog["arena_commit"])
    os.chdir(args.arena)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
    manifest.update(arena_commit=catalog["arena_commit"], catalog_sha256=digest(args.catalog),
                    arena_db_sha256=DB_SHA256, trace_sha256=digest(args.arena / "traces/simulate_trace_philly.csv"),
                    topology_sha256=digest(args.arena / "resources/sim_cluster_spec.json"),
                    executor_sha256=digest(Path(__file__)), python=sys.version)
    write_json(args.out / "run.json", manifest)
    start = perf_counter()
    worker(args)
    manifest["wall_seconds"] = round(perf_counter() - start, 3)
    write_json(args.out / "run.json", manifest)


if __name__ == "__main__":
    main()
