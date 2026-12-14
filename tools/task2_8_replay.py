"""Audit host bottlenecks and a fixed-placement resource envelope on Arena snapshots."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.task2_5_provenance import text_digest_matches
from tools.task2_8_prepare import DATA, ROOT, read_json, write_json

RESULTS = ROOT / "results/task2_8"
LEGACY_COSTS = ROOT / "data/arena/job_cpu_cost_mapping.csv"
SYNERGY_LABEL = "external_synergy_resource_rich_reference"
EPS = 1e-10


def gz_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load_legacy_costs(path):
    by_model = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            by_model[row["model_name"]].add(float(row["cpu_seconds_per_unit"]) * int(row["effective_units_per_gpu_sample"]))
    return {name: per_input.pop() for name, per_input in by_model.items() if len(per_input) == 1}


class ProfileEnvelope:
    """A discrete arithmetic bound on progress on one fixed node in one interval."""

    def __init__(self, catalog):
        self.cpu = catalog["cpu_cores"]
        # Store memory as integer quarter-GB units so budget comparisons are exact.
        self.ram = [round(4 * x) for x in catalog["host_memory_gb"]]
        minimum_ram = 4 * catalog["used_host_memory_gb_at_least"]
        self.points, self.saturation = {}, {}
        for model, profile in catalog["profiles"].items():
            self.points[model] = {
                (c, m): rate / profile["peak_speedup"]
                for c, row in zip(self.cpu, profile["normalized_throughput"], strict=True)
                for m, rate in zip(self.ram, row, strict=True) if m >= minimum_ram
            }
            full = [(c, m) for (c, m), rate in self.points[model].items() if isclose(rate, 1)]
            minimum = min(c for c, _ in full), min(m for _, m in full)
            if minimum not in full:
                raise ValueError(f"No joint minimum point at full reference speed for {model}")
            self.saturation[model] = minimum

    def baseline(self, model, c, m):
        _, measured_memory = max((cpu, mem) for cpu, mem in self.points[model] if cpu == c and mem <= m)
        return self.points[model][c, measured_memory]

    @lru_cache(maxsize=None)
    def options(self, model, c, m, fixed_memory):
        baseline = self.baseline(model, c, m)
        fair_mem = max(mem for _, mem in self.points[model] if mem <= m)
        options = [(cpu, ram, rate) for (cpu, ram), rate in self.points[model].items()
                   if rate >= baseline - EPS and (not fixed_memory or ram == fair_mem)]
        # Remove choices for which a weakly cheaper, equivalent-or-faster point exists.
        return tuple(x for x in options if not any(
            y != x and y[0] <= x[0] and y[1] <= x[1] and y[2] >= x[2] for y in options))

    @lru_cache(maxsize=None)
    def bound(self, classes, shares, c, m, fixed_memory=False):
        """Maximize the sum of rate fractions from profile points above each fair-share rate."""
        if len(classes) > shares:
            raise ValueError("Fewer resource shares than small jobs")
        cpu_budget, ram_budget = shares * c, shares * m
        frontier = {(0, 0): 0.0}
        for model in classes:
            next_frontier = {}
            for (used_cpu, used_ram), rate in frontier.items():
                for cpu, ram, add in self.options(model, c, m, fixed_memory):
                    key = used_cpu + cpu, used_ram + ram
                    if key[0] <= cpu_budget and key[1] <= ram_budget:
                        next_frontier[key] = max(rate + add, next_frontier.get(key, -1))
            frontier = next_frontier
        if not frontier:
            raise ValueError("Fair-share choices should always fit the node budget")
        return max(frontier.values())


def inspect_run(run, catalog, config, legacy_costs):
    meta = read_json(run / "run.json")
    if meta["rounds"] != config["rounds"] or meta["exit_code"] != 0 or not meta["observer"]:
        raise ValueError(f"Required a complete observed run at {run}")
    nodes = {row["node_id"]: row for row in read_json(run / "node_catalog.json")}
    capacity = sum(n["gpu_total"] for n in nodes.values())
    count, gpu_rounds, job_rounds, evidence = Counter(), Counter(), Counter(), Counter()
    gpu_rounds_by_type, active_nodes_by_type = Counter(), Counter()
    unique = defaultdict(set)
    groups = Counter()
    v100_round_groups = []
    examples = {}
    last_time = None
    n_rounds = 0
    peak_legacy_3 = 0
    for state in gz_jsonl(run / "round_state.jsonl.gz"):
        if (state["round_id"] != n_rounds or (last_time is not None
                and state["simulated_time"] - last_time != config["round_seconds"])):
            raise ValueError(f"Non-consecutive snapshots at {run}")
        last_time = state["simulated_time"]
        n_rounds += 1
        jobs = {row["job_id"]: row for row in state["jobs"]}
        placed = defaultdict(dict)
        by_job = Counter()
        for node_id, job_id, cards in state["allocations"]:
            node, job = nodes[node_id], jobs[job_id]
            if node["gpu_type"] != job["gpu_type"] or job_id in placed[node_id] or cards <= 0:
                raise ValueError(f"Invalid or duplicate node allocation for {job_id}")
            placed[node_id][job_id] = cards
            by_job[job_id] += cards
        for job_id, job in jobs.items():
            model = job["model_name"]
            if by_job[job_id] != job["total_job_gpus"] or job["job_gpu_throughput"] <= 0:
                raise ValueError(f"GPU allocation or rate did not reconcile for {job_id}")
            evidence[job["upstream_query"]["evidence"]] += 1
            if model in catalog["profiles"]:
                expected = catalog["profiles"][model]
                if (job["upstream_query"]["evidence"] != SYNERGY_LABEL or job["gpu_type"] != "v100"
                        or job["global_batch_size"] != expected["batch_images"] or by_job[job_id] != 1
                        or not isclose(job["job_gpu_throughput"], expected["reference_images_per_second"], abs_tol=0.001)):
                    raise ValueError(f"Small job used an unsupported GPU configuration: {job_id}")
            elif model not in legacy_costs:
                raise ValueError(f"No legacy CPU proxy for {model}")
            unique[model].add(job_id)
            job_rounds[model] += 1
            gpu_rounds[model] += by_job[job_id]
            gpu_rounds_by_type[job["gpu_type"]] += by_job[job_id]
        count["peak_running_small_jobs"] = max(count["peak_running_small_jobs"],
                                              sum(j["model_name"] in catalog["profiles"] for j in jobs.values()))
        this_round = Counter()
        for node_id, residents in placed.items():
            total_cards = nodes[node_id]["gpu_total"]
            if sum(residents.values()) > total_cards:
                raise ValueError(f"GPU oversubscription at {node_id}")
            count["active_node_rounds"] += 1
            active_nodes_by_type[nodes[node_id]["gpu_type"]] += 1
            count["multi_job_node_rounds"] += len(residents) > 1
            small, legacy_cards, legacy_cpu = [], 0, 0.
            for job_id, cards in residents.items():
                job = jobs[job_id]
                model = job["model_name"]
                if model in catalog["profiles"]:
                    small.append(model)
                else:
                    legacy_cards += cards
                    legacy_cpu += (cards / by_job[job_id]) * job["job_gpu_throughput"] * legacy_costs[model] / 0.7
            if legacy_cards:
                peak_legacy_3 = max(peak_legacy_3, legacy_cpu / (legacy_cards * 3))
            if small:
                count["small_node_rounds"] += 1
                count["small_with_legacy_node_rounds"] += legacy_cards > 0
                count["multiple_small_node_rounds"] += len(small) > 1
                count["different_small_models_node_rounds"] += len(set(small)) > 1
                count["small_full_gpu_node_rounds"] += len(small) + legacy_cards == total_cards
                key = (tuple(sorted(small)), total_cards, legacy_cards)
                groups[key] += 1
                this_round[key] += 1
                examples.setdefault(key, {"round_id": state["round_id"], "node_id": node_id})
        if this_round:
            v100_legacy_cards = sum(by_job[job_id] for job_id, job in jobs.items()
                                    if job["gpu_type"] == "v100" and job["model_name"] not in catalog["profiles"])
            v100_round_groups.append((v100_legacy_cards, this_round))
    if n_rounds != config["rounds"] or capacity != 1280:
        raise ValueError(f"Wrong simulator window or topology at {run}")
    native = run / "metrics"
    p = meta["policy"]
    jct = np.load(native / f"jct/{p}_jct.npy", allow_pickle=False)
    thr = np.load(native / f"thr/{p}_thr.npy", allow_pickle=False)
    queuing = np.load(native / f"queuing_time/{p}_queuing_time.npy", allow_pickle=False)
    if len(thr) != n_rounds or not all(np.isfinite(x).all() for x in (thr, jct, queuing)):
        raise ValueError(f"Incomplete native metrics at {run}")
    summary = {"scenario": meta["scenario"], "policy": p, "rounds": n_rounds, "cluster_gpu_count": capacity,
               "v100_cluster_gpu_count": sum(n["gpu_total"] for n in nodes.values() if n["gpu_type"] == "v100"),
               "all_node_rounds": n_rounds * len(nodes),
               "wall_seconds": meta["wall_seconds"], "native_gpu_reference_completed_jobs": len(jct),
               "native_gpu_reference_completed_mean_jct_s": fmean(jct) if len(jct) else None,
               "unique_running_jobs_by_model": {k: len(v) for k, v in sorted(unique.items())},
               "job_rounds_by_model": dict(job_rounds), "gpu_rounds_by_model": dict(gpu_rounds),
               "gpu_rounds_by_type": dict(gpu_rounds_by_type), "active_node_rounds_by_type": dict(active_nodes_by_type),
               "gpu_rounds": sum(gpu_rounds.values()), "small_gpu_rounds": sum(gpu_rounds[k] for k in catalog["profiles"]),
               "legacy_proxy_peak_cpu_demand_over_its_3_core_per_gpu_reserve": peak_legacy_3,
               "query_evidence_by_job_round": dict(evidence), **count}
    for key in ("small_node_rounds", "small_with_legacy_node_rounds", "multiple_small_node_rounds",
                "different_small_models_node_rounds", "small_full_gpu_node_rounds"):
        summary.setdefault(key, 0)
    return summary, groups, examples, v100_round_groups


def sweep(summary, groups, examples, v100_round_groups, model, experiment):
    for c in experiment["host_cpu_cores_per_gpu"]:
        for mem in experiment["host_memory_gb_per_gpu"]:
            ram = round(mem * 4)
            totals = Counter()
            witness, shortages = None, {}
            demands = {}
            for (classes, capacity, legacy), n in groups.items():
                shares = capacity - legacy
                baseline = sum(model.baseline(family, c, ram) for family in classes)
                supported_cpu_at_fair_ram = sum(max(rate for (_, m), rate in model.points[f].items()
                                                     if m <= ram) for f in classes)
                cpu_restricted_full = [model.baseline(f, c, model.ram[-1]) for f in classes]
                cpu_at_full_speed = sum(model.saturation[f][0] for f in classes)
                ram_at_full_speed = sum(model.saturation[f][1] for f in classes)
                demands[classes, capacity, legacy] = cpu_at_full_speed, ram_at_full_speed
                lost = len(classes) - baseline
                cpu_only = model.bound(classes, shares, c, ram, fixed_memory=True)
                joint = model.bound(classes, shares, c, ram)
                occupied = model.bound(classes, len(classes), c, ram)
                if not (baseline <= cpu_only + EPS <= joint + 2 * EPS <= len(classes) + 3 * EPS
                        and baseline <= occupied + EPS <= joint + 2 * EPS):
                    raise ValueError("Resource envelope violated rate or capacity bound")
                totals.update({
                    "cpu_shortage_node_rounds": n * (cpu_at_full_speed > shares * c),
                    "ram_shortage_node_rounds": n * (ram_at_full_speed > shares * ram),
                    "either_shortage_node_rounds": n * (cpu_at_full_speed > shares * c or ram_at_full_speed > shares * ram),
                    "affected_small_gpu_rounds": n * sum(model.baseline(f, c, ram) < 1 - EPS for f in classes),
                    "fair_share_lost_progress_gpu_rounds": n * lost,
                    "isolated_cpu_relief_gpu_rounds_at_fair_ram": n * (supported_cpu_at_fair_ram - baseline),
                    "isolated_ram_relief_gpu_rounds_at_fair_cpu": n * (sum(cpu_restricted_full) - baseline),
                    "remaining_loss_after_isolated_cpu_relief_gpu_rounds": n * (len(classes) - supported_cpu_at_fair_ram),
                    "cpu_only_recoverable_gpu_rounds": n * (cpu_only - baseline),
                    "joint_recoverable_gpu_rounds": n * (joint - baseline),
                    "occupied_slices_joint_recoverable_gpu_rounds": n * (occupied - baseline),
                })
                for resource, minimum, budget, divisor in (("cpu", cpu_at_full_speed, shares * c, 1),
                                                           ("ram", ram_at_full_speed, shares * ram, 4)):
                    ratio = minimum / budget
                    if ratio > 1 and (resource not in shortages or ratio > shortages[resource]["demand_over_budget"]):
                        shortages[resource] = {"small_models": classes, "matching_node_rounds": n,
                                               "node_gpu_capacity": capacity, "legacy_gpus_on_node": legacy,
                                               "small_jobs_full_speed_demand": minimum / divisor,
                                               "node_budget_after_legacy_reservation": budget / divisor,
                                               "demand_over_budget": ratio, **examples[(classes, capacity, legacy)]}
                if joint > cpu_only + EPS and (witness is None or joint - cpu_only > witness["joint_minus_cpu_only"] + EPS):
                    witness = {"small_models": classes, "cluster_gpu_count_on_node": capacity, "legacy_gpus_on_node": legacy,
                               "matching_node_rounds": n, "available_after_legacy_cpu_cores": shares * c,
                               "available_after_legacy_ram_gb": shares * ram / 4, "baseline": baseline,
                               "cpu_only": cpu_only, "joint": joint, "joint_minus_cpu_only": joint - cpu_only,
                               **examples[(classes, capacity, legacy)]}
            pool = {}
            for dimension, ratio, name in [(0, c, "cpu"), (1, ram, "ram")]:
                insufficient_steps = local_with_spare_pool = 0
                for v100_legacy_cards, current_groups in v100_round_groups:
                    pooled_budget = (summary["v100_cluster_gpu_count"] - v100_legacy_cards) * ratio
                    needed = sum(n * demands[key][dimension] for key, n in current_groups.items())
                    if needed > pooled_budget:
                        insufficient_steps += 1
                    else:
                        local_with_spare_pool += sum(n for key, n in current_groups.items()
                                                     if demands[key][dimension] > (key[1] - key[2]) * ratio)
                pool[f"v100_pool_{name}_shortage_rounds"] = insufficient_steps
                pool[f"node_{name}_shortage_rounds_with_sufficient_v100_pool"] = local_with_spare_pool
            all_gpu_rounds = summary["gpu_rounds"]
            small_gpu_rounds = summary["small_gpu_rounds"]
            v100_rounds = summary["gpu_rounds_by_type"]["v100"]
            yield {
                "cpu_cores_per_gpu": c, "memory_gb_per_gpu": mem, **totals, **pool,
                "cpu_shortage_active_node_round_fraction": totals["cpu_shortage_node_rounds"] / summary["active_node_rounds"],
                "ram_shortage_active_node_round_fraction": totals["ram_shortage_node_rounds"] / summary["active_node_rounds"],
                "affected_allocated_gpu_round_fraction": totals["affected_small_gpu_rounds"] / all_gpu_rounds,
                "gpu_weighted_reference_progress_loss": totals["fair_share_lost_progress_gpu_rounds"] / all_gpu_rounds,
                "gpu_weighted_progress_recoverable": totals["joint_recoverable_gpu_rounds"] / all_gpu_rounds,
                "v100_gpu_weighted_reference_progress_loss": totals["fair_share_lost_progress_gpu_rounds"] / v100_rounds,
                "v100_gpu_weighted_progress_recoverable": totals["joint_recoverable_gpu_rounds"] / v100_rounds,
                "small_gpu_weighted_reference_progress_loss": (totals["fair_share_lost_progress_gpu_rounds"] / small_gpu_rounds
                                                               if small_gpu_rounds else None),
                "small_gpu_weighted_joint_recoverable": (totals["joint_recoverable_gpu_rounds"] / small_gpu_rounds
                                                         if small_gpu_rounds else None),
                "qualified_ram_witness": witness, "maximum_shortage_witnesses": shortages,
            }


def compare_observer(results):
    a, b = (results / "fcfs" / name for name in ("mix40", "mix40_unobserved"))
    fields = ("thr", "jct", "queuing_time")
    matches = {name: np.array_equal(*[np.load(run / f"metrics/{name}/fcfs_{name}.npy", allow_pickle=False)
                                     for run in (a, b)]) for name in fields}
    if not all(matches.values()):
        raise ValueError(f"Observer changed the native metrics: {matches}")
    return {"native_values_identical": matches, "rounds": read_json(a / "run.json")["rounds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fcfs-only", action="store_true", help="Analyze completed FCFS results while the Crius run is pending")
    args = parser.parse_args()
    experiment = read_json(DATA / "experiment.json")
    catalog = read_json(args.inputs / "synergy_profiles.json")
    comparisons = compare_observer(args.runs)
    model = ProfileEnvelope(catalog)
    legacy_costs = load_legacy_costs(LEGACY_COSTS)
    runs = [("fcfs", name) for name in experiment["scenarios"]]
    if not args.fcfs_only:
        runs.append(("crius", "mix40"))
    validation = read_json(args.inputs / "trace_manifest.json")["scenarios"]
    scenarios = {}
    for policy, scenario in runs:
        run = args.runs / policy / scenario
        manifest = read_json(run / "run.json")
        if (manifest["trace_sha256"] != validation[scenario]["trace_sha256"]
                or not text_digest_matches(args.inputs / "synergy_profiles.json", manifest["external_profiles_sha256"])):
            raise ValueError(f"Run inputs differ from the replay inputs at {run}")
        summary, groups, examples, v100_round_groups = inspect_run(run, catalog, experiment, legacy_costs)
        realized = {name: summary["unique_running_jobs_by_model"].get(name, 0) for name in catalog["profiles"]}
        if {k: v for k, v in realized.items() if v} != validation[scenario]["added_by_model"]:
            raise ValueError(f"Offered small jobs were not all observed in {policy}/{scenario}: {realized}")
        rows = list(sweep(summary, groups, examples, v100_round_groups, model, experiment))
        primary, = [r for r in rows if r["cpu_cores_per_gpu"] == experiment["primary_host_cpu_cores_per_gpu"]
                    and r["memory_gb_per_gpu"] == experiment["primary_host_memory_gb_per_gpu"]]
        gate = {k: primary[k.removeprefix("minimum_")] >= v for k, v in experiment["go_gate"].items()}
        scenarios[f"{policy}/{scenario}"] = {"native_and_placement": summary, "primary_gate": gate,
                                              "primary_cpu_ram": primary, "budget_sweep": rows,
                                              "node_mix_groups": [{"small_models": classes, "gpu_capacity": cap,
                                                                   "legacy_gpu_count": legacy, "node_rounds": n,
                                                                   **examples[(classes, cap, legacy)]}
                                                                  for (classes, cap, legacy), n in groups.items()]}
    write_json(args.out or args.runs / "host_replay.json", {
        "evidence": "offline_fixed_placements_using_external_training_profiles",
        "progress_unit": "one allocated GPU-round at its own resource-rich training reference",
        "legacy_assumption": "unchanged progress with GPU-proportional CPU and RAM reservations",
        "rss_not_used_for_cluster_budget": True, "reference_by_model": {
            k: {"cores": c, "memory_gb": m / 4} for k, (c, m) in model.saturation.items()},
        "observed_vs_unobserved_fcfs": comparisons, "scenarios": scenarios})


if __name__ == "__main__":
    main()
