"""Summarize a continuous Task 2.9/3.0 run without dropping unfinished jobs."""

import argparse
from collections import Counter, defaultdict
from gzip import open as gzip_open
from itertools import islice
import json
from math import ceil, isfinite
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json


INTERVAL = 300
# Official sim_cluster_spec.json in creation order, with hardware_specs.NODE_CAPACITY.
TOPOLOGY_HASH = "4ba03097d4d3613dd01f842246b50cadd0e58b59e413f2cc44feaa89a46c76ac"
TYPES = {"a100": (80, 4), "v100": (20, 16), "a40": (160, 2), "a10": (160, 2)}
NODES = {f"node_{i:02}": gpu for i, gpu in enumerate(
    (gpu for gpu, (count, _) in TYPES.items() for _ in range(count)), 1)}
CAPACITY = {gpu: count * width for gpu, (count, width) in TYPES.items()}
GPUS = sum(CAPACITY.values())
WINDOWS = ((0, 240), (240, 960), (960, 1200), (1200, 1440), (960, 1440))


def pct(n, d):
    return 100 * n / d if d else None


def physical_counts(row, jobs, config):
    """One count per physical card and per node, including multi-host jobs."""
    node_usage = defaultdict(lambda: [0, 0, 0., 0.])  # jobs, GPUs, cores, GB
    stats = Counter()
    for item in row["running"]:
        gpu = item["gpu"]
        record = jobs[item["job"]]
        seen = set()
        n = 0
        for node, cards, cpu, ram in item["nodes"]:
            if node in seen or NODES[node] != gpu or cards <= 0 or not (0 < cpu and 0 < ram):
                raise ValueError(f"Invalid allocation in round {row['round']} on {node}")
            seen.add(node)
            used = node_usage[node]
            used[0] += 1
            used[1] += cards
            used[2] += cpu
            used[3] += ram
            n += cards
        g, e = item["gpu_samples_per_s"], item["effective_samples_per_s"]
        if not n or not isfinite(g) or not (0 <= e <= g and g > 0):
            raise ValueError(f"Invalid rate or placement for {item['job']}")
        stats["allocated"] += n
        stats[gpu] += n
        stats["fallback"] += n * (item["evidence"] == "native_fallback")
        stats["exact"] += n * (item["evidence"] == "exact")
        stats["slowed"] += n * (e < g - 1e-9)
        loss = n * (1 - e / g)
        stats["lost"] += loss
        stats["lost_" + item["evidence"]] += loss
        # At F=1 the supply ceiling scales with allocated cards in the standard mapping.
        if (config.get("input_map", "cards") == "cards" and record["template"] != "legacy"
                and config.get("policy") not in ("unlimited", "native")):
            cap = record["k_samples_per_s"] * n / record["requested_gpus"]
            if e > cap + 1e-7:
                raise ValueError(f"Logged rate exceeds the host ceiling for {item['job']}")
            stats["k_count"] += n
            stats["k_lost"] += n * max(0., 1 - cap / g)

    if stats["fallback"] + stats["exact"] != stats["allocated"]:
        raise ValueError("Unknown performance evidence label")
    stats["active_nodes"] = len(node_usage)
    for node, (count, cards, cpu, ram) in node_usage.items():
        gpu = NODES[node]
        width = TYPES[gpu][1]
        if cards > width or cpu > width * config["cpu"] + 1e-7 or ram > width * config["ram"] + 1e-7:
            raise ValueError(f"Node over budget in round {row['round']} on {node}")
        stats["cpu"] += cpu
        stats["ram"] += ram
        stats["active_capacity"] += width
        stats["full_nodes"] += cards == width
        stats["shared_nodes"] += count > 1
        stats["on_shared"] += cards * (count > 1)
        stats["on_partial"] += cards * (cards < width)
        stats["busy_" + gpu] += 1
    return stats


class Window:
    def __init__(self):
        self.rounds = 0
        self.totals = Counter()
        self.wait = Counter()
        self.peak_pending = self.peak_gpus = 0
        self.first = self.last = self.carried = None

    def add(self, row, stats, prior, state, arrived, finished):
        if not self.rounds:
            self.carried = prior
            self.first = state
        self.last = state
        self.rounds += 1
        t = self.totals
        t.update(stats)
        self.wait.update(row["pending"])
        self.peak_pending = max(self.peak_pending, state["pending"])
        self.peak_gpus = max(self.peak_gpus, stats["allocated"])
        t["arrivals"] += arrived
        t["finished"] += finished
        t["running"] += state["running"]
        t["with_queue"] += state["pending"] > 0
        t["queue_with_free_cards"] += state["pending"] > 0 and stats["allocated"] < GPUS
        t["queue_and_limited"] += state["pending"] > 0 and stats["slowed"] > 0
        t["full"] += stats["allocated"] == GPUS
        t["at_least_90"] += stats["allocated"] >= GPUS * .9
        for gpu, (count, _) in TYPES.items():
            t["saturated_" + gpu] += stats[gpu] == CAPACITY[gpu]
            t["empty_node_" + gpu] += stats["busy_" + gpu] < count

    def summary(self, config):
        t, length = self.totals, self.rounds
        n, possible = t["allocated"], length * GPUS
        observed = self.carried["running"] + self.carried["pending"] + t["arrivals"]
        wait = sum(self.wait.values())
        if observed != t["finished"] + self.last["pending"] + self.last["running"]:
            raise ValueError("Window job accounting mismatch")
        return {
            "rounds": length, "before_first_decision": self.carried,
            "after_first_decision": self.first, "after_last_decision": self.last,
            "arrivals": t["arrivals"], "completions": t["finished"],
            "observed_jobs": observed, "unfinished_jobs": observed - t["finished"],
            "gpu_rounds": n, "gpu_hours": n * INTERVAL / 3600,
            "mean_gpu_allocation_pct": pct(n, possible), "peak_gpu_allocation_pct": pct(self.peak_gpus, GPUS),
            "rounds_at_least_90pct": t["at_least_90"], "full_rounds": t["full"],
            "by_gpu": {gpu: {
                "gpu_rounds": t[gpu], "mean_gpu_allocation_pct": pct(t[gpu], cap * length),
                "full_rounds": t["saturated_" + gpu],
                "rounds_with_empty_node": t["empty_node_" + gpu],
            } for gpu, cap in CAPACITY.items()},
            "queue": {
                "rounds_with_pending": t["with_queue"], "peak_pending": self.peak_pending,
                "mean_pending": wait / length, "mean_running": t["running"] / length,
                "distinct_pending_jobs": len(self.wait), "pending_job_rounds": wait,
                "pending_job_seconds": wait * INTERVAL,
                "max_observed_wait_s": max(self.wait.values(), default=0) * INTERVAL,
                "rounds_with_pending_and_free_gpu": t["queue_with_free_cards"],
                "rounds_with_pending_and_data_slowdown": t["queue_and_limited"],
            },
            "nodes": {
                "active_node_rounds": t["active_nodes"], "full_node_rounds": t["full_nodes"],
                "colocated_node_rounds": t["shared_nodes"],
                "colocated_pct_of_active_nodes": pct(t["shared_nodes"], t["active_nodes"]),
                "gpu_rounds_on_colocated_nodes_pct": pct(t["on_shared"], n),
                "gpu_rounds_on_partially_filled_nodes_pct": pct(t["on_partial"], n),
            },
            "host": {
                "cpu_core_rounds": t["cpu"], "ram_gb_rounds": t["ram"],
                "cpu_budget_assigned_pct": pct(t["cpu"], possible * config["cpu"]),
                "ram_budget_assigned_pct": pct(t["ram"], possible * config["ram"]),
                "cpu_active_node_budget_assigned_pct": pct(t["cpu"], t["active_capacity"] * config["cpu"]),
                "ram_active_node_budget_assigned_pct": pct(t["ram"], t["active_capacity"] * config["ram"]),
                "slowed_gpu_rounds": t["slowed"], "slowed_gpu_pct": pct(t["slowed"], n),
                "gpu_weighted_loss_pp": pct(t["lost"], n),
                "loss_if_templates_saturate_pp": pct(t["k_lost"], n) if t["k_count"] == n else None,
                "loss_exact_pp": pct(t["lost_exact"], t["exact"]),
                "loss_fallback_pp": pct(t["lost_native_fallback"], t["fallback"]),
            },
            "native_fallback_gpu_rounds": t["fallback"], "native_fallback_pct": pct(t["fallback"], n),
        }


def audit(config, records, rows):
    if config.get("topology_sha256", TOPOLOGY_HASH) != TOPOLOGY_HASH or config.get("skip_rounds", 0):
        raise ValueError("Expected the official topology, starting at round zero")
    end = config["rounds"]
    jobs = {r["job"]: r for r in records}
    if len(jobs) != len(records):
        raise ValueError("Duplicate job records")
    starts, completions = defaultdict(set), defaultdict(set)
    for j, rec in jobs.items():
        starts[rec["arrive_round"]].add(j)
        if rec.get("completion_time_s") is not None:
            completions[rec["completion_time_s"]].add(j)
    windows = defaultdict(Window)
    previous = set()
    state = {"round": None, "running": 0, "pending": 0, "allocated_gpus": 0}
    for i, row in enumerate(rows):
        if i == 0:
            origin = row["interval_start_s"]
        if row["round"] != i or row["interval_start_s"] != origin + INTERVAL * i:
            raise ValueError(f"Discontinuous round or clock at index {i}")
        active = set(row["pending"]) | {r["job"] for r in row["running"]}
        finished = completions.get(row["interval_start_s"], set())
        arrivals = starts.get(i, set())
        if (len(active) != len(row["pending"]) + len(row["running"])
                or not finished <= previous or active != (previous | arrivals) - finished):
            raise ValueError(f"Inconsistent job states at round {i}")
        stats = physical_counts(row, jobs, config)
        current = {"round": i, "running": len(row["running"]), "pending": len(row["pending"]),
                   "allocated_gpus": stats["allocated"]}
        keys = ["all"]
        if i < end:
            keys.extend(f"{lo}-{min(hi, end) - 1}" for lo, hi in WINDOWS if lo <= i < hi)
        for key in set(keys):
            windows[key].add(row, stats, state, current, len(arrivals), len(finished))
        state, previous = current, active
    if not windows or windows["all"].rounds < end or windows["all"].totals["arrivals"] != len(records):
        raise ValueError("Incomplete arrival window or jobs outside the recorded trajectory")
    if windows["all"].totals["finished"] != sum(map(len, completions.values())):
        raise ValueError("Completion outside the recorded trajectory")
    waits = windows["all"].wait
    for j, rec in jobs.items():
        if rec.get("completion_time_s") is not None and "queue_s" in rec and rec["queue_s"] != waits[j] * INTERVAL:
            raise ValueError(f"Queue ledger disagrees with pending history for {j}")
    observed = sorted(waits[j] * INTERVAL for j in jobs)
    return {
        "gpu_capacity": GPUS, "interval_s": INTERVAL, "submission_rounds": end,
        "definitions": {
            "windows": "Inclusive event indices. Named windows omit drain. All includes drain if present.",
            "carried": "Previous post-scheduling state before arrivals and completions at the first decision.",
            "queue": "Post-decision pending intervals, including suspensions and unfinished jobs, clipped to window.",
            "saturation": "Post-decision GPU allocation, not utilization. Free cards need not admit pending jobs.",
            "host": "Assigned budgets, not measured utilization. Loss = 100 * GPU-weighted mean(1 - effective/G).",
            "colocation": "At least two different running jobs on the same physical node.",
        },
        "unfinished_pending_seconds": sum(waits[j] * INTERVAL for j in previous),
        "mean_observed_queue_s_all_arrivals": sum(observed) / len(observed) if observed else None,
        "p95_observed_queue_s_all_arrivals": observed[ceil(.95 * len(observed)) - 1] if observed else None,
        "windows": {key: value.summary(config) for key, value in sorted(windows.items())},
    }


def native_reference(path, config):
    """Audit occupancy alone on the archived native Philly run, without imputing host budgets."""
    manifest = read_json(path / "run.json")
    if (manifest["inputs"]["trace_file"]["sha256"] != config["trace_sha256"]
            or manifest["inputs"]["cluster_file"]["sha256"] != TOPOLOGY_HASH
            or manifest["commit"] != config["arena_commit"]):
        raise ValueError("Reference run provenance mismatch")
    end = min(config["rounds"], WINDOWS[-1][1])
    source = path / "round_state.jsonl.gz"
    stats = []
    with gzip_open(source, "rt", encoding="utf-8") as rows:
        for i, line in enumerate(islice(rows, end)):
            row = json.loads(line)
            if row["round_id"] != i:
                raise ValueError("Missing native round")
            used, tenants = Counter(), Counter()
            for node, _, cards in row["allocations"]:
                used[node] += cards
                tenants[node] += 1
            n = sum(used.values())
            stats.append((n, len(used), sum(k > 1 for k in tenants.values()),
                          sum(k for node, k in used.items() if k < TYPES[NODES[node]][1]),
                          sum(NODES[node] == "v100" for node in used) < TYPES["v100"][0], n == GPUS))
    if len(stats) != end:
        raise ValueError("Native archive does not cover the submission window")
    windows = {}
    for lo, hi in WINDOWS:
        if lo >= end:
            continue
        hi = min(hi, end)
        cards, active, shared, partial, empty, full = map(sum, zip(*stats[lo:hi]))
        windows[f"{lo}-{hi - 1}"] = {
            "mean_gpu_allocation_pct": pct(cards, GPUS * (hi - lo)), "full_rounds": full,
            "colocated_pct_of_active_nodes": pct(shared, active),
            "gpu_rounds_on_partially_filled_nodes_pct": pct(partial, cards),
            "rounds_with_empty_v100_node": empty,
        }
    return {"sha256": digest(source), "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--archive", type=Path, help="Optional Task 2.7 instrumented run directory")
    args = parser.parse_args()
    config = read_json(args.run / "run.json")
    with gzip_open(args.run / "rounds.jsonl.gz", "rt", encoding="utf-8") as rows:
        result = audit(config, read_json(args.run / "jobs.json"), map(json.loads, rows))
    if args.archive:
        result["task2_7_native"] = native_reference(args.archive, config)
    result["run"] = args.run.name
    result["inputs_sha256"] = {name: digest(args.run / name) for name in ("jobs.json", "run.json", "rounds.jsonl.gz")}
    write_json(args.out, result)


if __name__ == "__main__":
    main()
