"""Audit preserved decisions and quantify the offline headroom of selected placements."""

import argparse
from collections import Counter, defaultdict
from gzip import open as gzip_open
import json
from itertools import islice
from math import isclose
from pathlib import Path
from statistics import fmean

from task2_8_prepare import ROOT, read_json, write_json
from task2_8_replay import ProfileEnvelope
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel


def read_rounds(path):
    with gzip_open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(row) for row in stream]


def verify_controls(out):
    native, segmented = [out / name for name in ("r_native", "r_segmented")]
    a, b = [read_rounds(path / "rounds.jsonl.gz") for path in (native, segmented)]
    native_jobs, segmented_jobs = [{row["job"]: row for row in read_json(path / "jobs.json")}
                                   for path in (native, segmented)]

    def signature(row):
        return row["round"], row["pending"], [(r["job"], r["gpu"], r["nodes"]) for r in row["running"]]

    unequal = [i for i, (x, y) in enumerate(zip(a, b)) if signature(x) != signature(y)]
    jct_changes = [segmented_jobs[job]["jct_s"] - row["jct_s"]
                   for job, row in native_jobs.items() if "jct_s" in row and "jct_s" in segmented_jobs[job]]
    return {"native_rounds": len(a), "segmented_rounds": len(b), "first_placement_or_queue_difference": min(unequal)
            if unequal else None, "different_common_rounds": len(unequal), "matched_finished_jobs": len(jct_changes),
            "different_jcts": sum(x != 0 for x in jct_changes),
            "mean_segmented_minus_native_jct_s": fmean(jct_changes) if jct_changes else None}


def check_archived_native(out):
    archive = ROOT / "results/task2_7/crius_2000_instrumented"
    rounds = read_json(out / "r_native/run.json")["rounds"]
    native = read_rounds(out / "r_native/rounds.jsonl.gz")[:rounds]
    with gzip_open(archive / "round_state.jsonl.gz", "rt", encoding="utf-8") as stream:
        previous = [json.loads(line) for line in islice(stream, rounds)]
    with gzip_open(archive / "state_proofs.jsonl.gz", "rt", encoding="utf-8") as stream:
        proofs = [json.loads(line) for line in islice(stream, rounds)]
    mismatches = []
    for current, old in zip(native, previous, strict=True):
        allocation = sorted((node, job["job"], cards) for job in current["running"]
                            for node, cards, _, _ in job["nodes"])
        if allocation != sorted(map(tuple, old["allocations"])) or current["interval_start_s"] != old["interval_start"]:
            mismatches.append(current["round"])
    end = native[-1]["interval_start_s"]
    native_jct = sorted(r["jct_s"] for r in read_json(out / "r_native/jobs.json")
                       if "jct_s" in r and r["completion_time_s"] <= end)
    archived_jct = sorted(value for row in proofs for value in row["jct"])
    return {"rounds_compared": len(native), "placement_or_start_time_differences": mismatches,
            "native_prefix_completion_count": len(native_jct), "archived_prefix_completion_count": len(archived_jct),
            "prefix_jct_multiset_matches": native_jct == archived_jct}


def task28_check():
    replay = read_json(ROOT / "results/task2_8/host_replay.json")
    old_catalog = read_json(ROOT / "data/arena/task2_8/synergy_profiles.json")
    model = ProfileEnvelope(old_catalog)
    results = {}
    for name in ("fcfs/mix40", "crius/mix40"):
        row = replay["scenarios"][name]
        gpu_rounds = row["native_and_placement"]["gpu_rounds"]
        loss = 0
        for group in row["node_mix_groups"]:
            models = group["small_models"]
            remaining_slices = group["gpu_capacity"] - group["legacy_gpu_count"]
            cpu = max(c for c in model.cpu if c * len(models) <= 6 * remaining_slices)
            mem = max(m for m in model.ram if m * len(models) <= 250 * remaining_slices)
            loss += group["node_rounds"] * sum(1 - model.points[model_name][cpu, mem] for model_name in models)
        results[name] = {"prop_loss_pp": 100 * row["primary_cpu_ram"]["gpu_weighted_reference_progress_loss"],
                         "share_loss_pp": 100 * loss / gpu_rounds}
    return results


def topology(path):
    counts, = read_json(path)
    widths = {"a100": 4, "v100": 16, "a40": 2, "a10": 2}
    return {f"node_{number:02}": (gpu, widths[gpu]) for number, gpu in enumerate(
        [gpu for gpu, config in counts.items() for _ in range(config["node_num"])], 1)}


def reproduce_shared_rates(host, placement, nodes, jobs, running):
    used = Counter()
    for assignments in placement.values():
        used.update(dict(assignments))
    return {name: min(running[name]["gpu_samples_per_s"], host.limit(jobs[name], [
        (node, cards, *host.node_share(nodes[node][1], used[node], cards)) for node, cards in assignments]))
        for name, assignments in placement.items()}


def scan_single_node_moves(host, placement, nodes, jobs, running, base_rates):
    """Try moving one single-node job on the same GPU type and layout without harming others."""
    occupancy = Counter()
    for allocations in placement.values():
        occupancy.update(dict(allocations))
    seen = Counter()
    witness = None
    for job, allocations in placement.items():
        if len(allocations) != 1 or base_rates[job] >= running[job]["gpu_samples_per_s"] - 1e-9:
            continue
        seen["constrained_single_node_job_rounds"] += 1
        ((source, cards),) = allocations
        same_gpu, _ = nodes[source]
        destinations = [dst for dst, (gpu, width) in nodes.items()
                        if dst != source and gpu == same_gpu and width - occupancy[dst] >= cards]
        if not destinations:
            continue
        seen["with_gpu_feasible_destination"] += 1
        # Destinations with the same width and occupancy confer the same target speed.
        # Existing jobs may differ, so check them individually before accepting any move.
        any_gain = any_full = False
        for dst in destinations:
            cpu, ram = host.node_share(nodes[dst][1], occupancy[dst] + cards, cards)
            new_target = min(running[job]["gpu_samples_per_s"], host.limit(jobs[job], [(dst, cards, cpu, ram)]))
            if new_target <= base_rates[job] + 1e-9:
                continue
            trial = dict(placement, **{job: [(dst, cards)]})
            trial_rates = reproduce_shared_rates(host, trial, nodes, jobs, running)
            if any(trial_rates[j] < base_rates[j] - 1e-9 for j in trial if j != job):
                continue
            any_gain = True
            any_full |= isclose(new_target, running[job]["gpu_samples_per_s"], rel_tol=1e-9)
            witness = {"job": job, "from": source, "to": dst, "gpu": same_gpu, "cards": cards,
                       "initial_samples_per_s": base_rates[job], "trial_samples_per_s": new_target}
            if any_full:
                break
        seen["with_move_improving_without_injury"] += any_gain
        seen["with_move_restoring_gpu_reference"] += any_full
        seen["gpu_spare_without_move_restoring_gpu_reference"] += not any_full
    return dict(seen), witness


def scan_gpu_choices(host, placement, nodes, jobs, running, base, optimal):
    """Probe exact same-card GPU/layout alternatives with enough free GPUs in the snapshot."""
    used = Counter()
    for allocations in placement.values():
        used.update(dict(allocations))
    nodes_by_type = defaultdict(list)
    for node, (gpu, _) in nodes.items():
        nodes_by_type[gpu].append(node)
    counts = Counter()
    witness = None
    for job, current in placement.items():
        observed = running[job]
        if observed["evidence"] != "exact":
            continue
        cards = sum(n for _, n in current)
        old_gpus = dict(current)
        for option in optimal[jobs[job]["model_key"], cards]:
            gpu = option["gpu_type"]
            width = int(option["gpus_per_host"])
            number = int(option["num_hosts"])
            if gpu == observed["gpu"] and sorted(old_gpus.values()) == [width] * number:
                continue
            destinations = sorted(nodes_by_type[gpu], key=lambda node: used[node] - old_gpus.get(node, 0))
            if len(destinations) < number:
                continue
            batch = jobs[job]["batch"]
            gpu_rate = round(batch / option["iteration_seconds"], 3)
            seconds = round(batch / gpu_rate, 3)
            alt_g = batch / seconds
            remaining = [(node, used[node] - old_gpus.get(node, 0)) for node in destinations[:number]]
            if any(nodes[node][1] < reserved + width for node, reserved in remaining):
                # Check the full list for heterogeneity in capacity within the same GPU type.
                continue
            bundle = [(node, width, *host.node_share(nodes[node][1], reserved + width, width))
                      for node, reserved in remaining]
            alt_rate = min(alt_g, host.limit(jobs[job], bundle))
            counts["feasible_exact_alternatives"] += 1
            gpu_delta = alt_g - observed["gpu_samples_per_s"]
            effective_delta = alt_rate - base[job]
            if (gpu_delta > 1e-9 and effective_delta < -1e-9) or (gpu_delta < -1e-9 and effective_delta > 1e-9):
                counts["job_level_rank_reversals"] += 1
                witness = {"job": job, "from_type": observed["gpu"], "to_type": gpu,
                           "from_nodes": list(old_gpus), "to_nodes": [node for node, _ in remaining],
                           "gpu_delta_samples_per_s": gpu_delta, "effective_delta_samples_per_s": effective_delta}
            elif abs(effective_delta) <= 1e-9 and abs(gpu_delta) > 1e-9:
                counts["different_gpu_rates_tied_by_host_limit"] += 1
    return dict(counts), witness


def fixed_placement_bound(host, placement, nodes, jobs, running, base_rates, fixed_ram=False):
    """Solve a finite-profile, two-resource bound with exact placement and no regressions."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    lower, upper, cost, integer = [], [], [], []
    row_low, row_high, ii, jj, values = [], [], [], [], []

    def variable(lo=0., hi=1., weight=0., is_integer=0):
        index = len(cost)
        lower.append(lo)
        upper.append(hi)
        cost.append(weight)
        integer.append(is_integer)
        return index

    def constraint(coeff, lo, hi):
        index = len(row_low)
        row_low.append(lo)
        row_high.append(hi)
        for column, value in coeff.items():
            ii.append(index)
            jj.append(column)
            values.append(value)

    cap_cpu, cap_ram = defaultdict(dict), defaultdict(dict)
    occupancy = Counter()
    for allocations in placement.values():
        occupancy.update(dict(allocations))
    floor = 0.0
    denominator = 0
    for name, allocations in placement.items():
        record = jobs[name]
        if record["template"] == "legacy":
            raise ValueError("Choose a mixed workload for the finite-profile optimization")
        total_cards = sum(n for _, n in allocations)
        gpu_rate = running[name]["gpu_samples_per_s"]
        base_fraction = min(1.0, base_rates[name] / gpu_rate)
        gpu_var = variable(lo=base_fraction, weight=-total_cards)
        floor += base_fraction * total_cards
        denominator += total_cards
        for node, cards in allocations:
            width = nodes[node][1]
            values_by_bundle = {}
            fraction = host.catalog["templates"][record["template"]]["fractions"]
            ram_options = host.catalog["ram_gb_per_gpu"]
            fixed_point = None
            if fixed_ram:
                _, allocated_ram = host.node_share(width, occupancy[node], cards)
                fixed_point = max(ram for ram in ram_options if ram * cards <= allocated_ram + 1e-8)
            for i, cpu in enumerate(host.catalog["cpu_per_gpu"]):
                if cpu * cards > host.cpu * width:
                    continue
                for j, ram in enumerate(ram_options):
                    if ram * cards > host.ram * width or (fixed_ram and ram != fixed_point):
                        continue
                    # The analyzed runs use input sharding by local GPU count.
                    limit = (record["k_samples_per_s"] * total_cards / record["requested_gpus"]
                             * fraction[i][j] / gpu_rate)
                    achievable = min(1.0, limit)
                    if achievable + 1e-9 >= base_fraction:
                        values_by_bundle[cpu * cards, ram * cards] = achievable
            bundles = [(cpu, ram, rate) for (cpu, ram), rate in values_by_bundle.items() if not any(
                (a, b) != (cpu, ram) and a <= cpu and b <= ram and value >= rate
                for (a, b), value in values_by_bundle.items())]
            one_choice, limit = {}, {gpu_var: 1}
            for cpu, ram, attainable in bundles:
                point = variable(is_integer=1)
                one_choice[point], limit[point] = 1, -attainable
                cap_cpu[node][point], cap_ram[node][point] = cpu, ram
            constraint(one_choice, 1., 1.)
            constraint(limit, -float("inf"), 0.)
    for node, coefficients in cap_cpu.items():
        constraint(coefficients, 0., host.cpu * nodes[node][1])
        constraint(cap_ram[node], 0., host.ram * nodes[node][1])
    matrix = coo_matrix((values, (ii, jj)), shape=(len(row_low), len(cost))).tocsc()
    result = milp(cost, integrality=integer, bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(matrix, row_low, row_high), options={"time_limit": 4.0})
    dual = getattr(result, "mip_dual_bound", None)
    return {"solver_status": int(result.status),
            "gpu_weighted_share_loss_pp": 100 * (1 - floor / denominator),
            "additional_gain_feasible_pp": max(0., 100 * (-result.fun - floor) / denominator)
            if result.fun is not None else None,
            "additional_gain_upper_bound_pp": max(0., 100 * (-dual - floor) / denominator)
            if dual is not None else (100 * (1 - floor / denominator) if result.status == 1 else None)}


def headroom(path, catalog, nodes):
    records = {row["job"]: row for row in read_json(path / "jobs.json")}
    manifest = read_json(path / "run.json")
    host = HostModel(catalog, "share", manifest["cpu"], manifest["ram"], "cards")
    rounds = read_rounds(path / "rounds.jsonl.gz")
    eligible = [r for r in rounds if any(
        x["effective_samples_per_s"] < x["gpu_samples_per_s"] - 1e-9 for x in r["running"])]
    prop_loss = ceiling_loss = gpu_rounds = 0.
    for row in rounds:
        for job in row["running"]:
            job_info = records[job["job"]]
            cards = sum(local_cards for _, local_cards, _, _ in job["nodes"])
            gpu_rate = job["gpu_samples_per_s"]
            unlimited_host = job_info["k_samples_per_s"] * cards / job_info["requested_gpus"]
            prop_loss += cards * (1 - job["effective_samples_per_s"] / gpu_rate)
            ceiling_loss += cards * (1 - min(unlimited_host / gpu_rate, 1.0))
            gpu_rounds += cards
    losses = {"allocated_gpu_rounds": gpu_rounds,
              "observed_prop_loss_pp": 100 * prop_loss / gpu_rounds,
              "intrinsic_k_ceiling_loss_pp_if_all_templates_saturate": 100 * ceiling_loss / gpu_rounds}
    if not eligible:
        return {"eligible_rounds": 0, "sample": [], "progress_loss_components": losses}
    optimal = defaultdict(list)
    for profile in catalog["optimal"]:
        optimal[profile["model_key"], int(profile["num_gpus"])].append(profile)
    sample = []
    by_phase = {"arrival_window": [r for r in eligible if r["round"] < manifest["rounds"]],
                "drain": [r for r in eligible if r["round"] >= manifest["rounds"]]}
    for phase, candidates in by_phase.items():
        points = min(12, len(candidates))
        for index in range(points):
            row = candidates[index * len(candidates) // points]
            running = {r["job"]: r for r in row["running"]}
            placement = {name: [(node, cards) for node, cards, _, _ in r["nodes"]] for name, r in running.items()}
            base = reproduce_shared_rates(host, placement, nodes, records, running)
            moves, witness = scan_single_node_moves(host, placement, nodes, records, running, base)
            choices, choice_witness = scan_gpu_choices(host, placement, nodes, records, running, base, optimal)
            bound = fixed_placement_bound(host, placement, nodes, records, running, base)
            cpu = fixed_placement_bound(host, placement, nodes, records, running, base, fixed_ram=True)
            sample.append({"phase": phase, "round": row["round"], **bound, "same_type_moves": moves,
                           "placement_witness": witness, "exact_gpu_choices": choices, "rank_witness": choice_witness,
                           "cpu_only_bound": cpu})
    return {"eligible_rounds": len(eligible), "sample": sample, "progress_loss_components": losses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--arena", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=int, choices=(3, 6), action="append", help="Analyze only completed budget groups")
    args = parser.parse_args()
    catalog = read_json(CATALOG)
    nodes = topology(args.arena / "resources/sim_cluster_spec.json")
    summary = {"task28_independent_reproduction": task28_check(), "timing_control": verify_controls(args.runs),
               "archived_native_parity": check_archived_native(args.runs),
               "headroom": {f"c{cpu}_mix50_s2901_prop": headroom(
                   args.runs / f"c{cpu}_mix50_s2901_prop", catalog, nodes) for cpu in (args.cpu or (3, 6))}}
    write_json(args.out, summary)


if __name__ == "__main__":
    main()
