"""Build an auditable catalog for the Task 2.9 CPU-only experiments."""

import argparse
import csv
from collections import Counter, defaultdict
import json
from math import isfinite, prod
from pathlib import Path

from task2_8_prepare import DATA, ROOT, digest, read_json, write_json


CATALOG = ROOT / "data/arena/task2_9/host_profiles.json"
SOURCES = {
    "optimal": ROOT / "data/arena/optimal_records.csv",
    "estimates": ROOT / "data/arena/arena_estimate_records.csv",
    "synergy": DATA / "synergy_profiles.json",
    "legacy": ROOT / "data/arena/job_cpu_cost_mapping.csv",
}
TEMPLATES = {"low_sensitivity": "resnet50", "cpu_sensitive": "resnet18", "cpu_cache_sensitive": "shufflenet"}


def load_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def valid(row):
    return row["status"] == "ok" and 0 < float(row["iteration_time_s"]) <= 300


def make_catalog():
    gpu_fields = ("model_key", "device_key", "gpu_type", "num_gpus", "num_hosts", "gpus_per_host")
    optimal = {}
    for row in (row for row in load_rows(SOURCES["optimal"]) if valid(row)):
        entry = {key: row[key] for key in gpu_fields}
        entry.update(iteration_seconds=float(row["iteration_time_s"]),
                     samples_per_second=float(row["throughput_samples_per_s"]))
        key = (row["model_key"], row["device_key"])
        if key in optimal:
            raise ValueError(f"Duplicate optimal key {key}")
        optimal[key] = entry
    estimates = defaultdict(list)
    rejected = Counter()
    for row in load_rows(SOURCES["estimates"]):
        if not valid(row):
            rejected["invalid_or_over_300s"] += 1
            continue
        key = (row["model_key"], row["device_key"])
        if key not in optimal:
            rejected["no_exact_optimal"] += 1
            continue
        degrees = tuple(json.loads(row["parallel_degrees"]))
        if len(degrees) != 3 or min(degrees) < 1 or prod(degrees) != int(row["num_gpus"]):
            raise ValueError(f"Invalid parallel degrees at {key}: {degrees}")
        estimates[key].append({"degrees": degrees, "source_list_index": int(row["list_index"]),
                               "estimate_iteration_seconds": float(row["iteration_time_s"]),
                               "estimate_samples_per_second": float(row["throughput_samples_per_s"])})

    groups = []
    rejected_groups = defaultdict(list)
    for key, rows in sorted(estimates.items()):
        degrees = {r["degrees"] for r in rows}
        if len(degrees) < 2:
            rejected_groups["fewer_than_two_degrees"].append(key)
            continue
        if len(degrees) < len(rows):
            rejected_groups["ambiguous_degrees"].append(key)
            continue
        best = max(r["estimate_samples_per_second"] for r in rows)
        groups.append({"model_key": key[0], "device_key": key[1], "candidates": [
            {**row, "anchored_samples_per_second": optimal[key]["samples_per_second"]
             * (row["estimate_samples_per_second"] / best)} for row in rows]})

    external = read_json(SOURCES["synergy"])
    cpu_points = external["cpu_cores"]
    minimum = external["used_host_memory_gb_at_least"]
    memory_columns = [(index, value) for index, value in enumerate(external["host_memory_gb"]) if value >= minimum]
    memory_points = [value for _, value in memory_columns]
    templates = {}
    for label, name in TEMPLATES.items():
        profile = external["profiles"][name]
        surface = [[row[index] / profile["peak_speedup"] for index, _ in memory_columns]
                   for row in profile["normalized_throughput"]]
        if (len(cpu_points) != len(surface) or sorted(set(cpu_points)) != cpu_points
                or sorted(set(memory_points)) != memory_points):
            raise ValueError("Invalid Synergy axes")
        for i, row in enumerate(surface):
            for j, value in enumerate(row):
                if (not isfinite(value) or not 0 < value <= 1 or (i and value < surface[i - 1][j])
                        or (j and value < row[j - 1])):
                    raise ValueError(f"Invalid or nonmonotone profile {label}: {(i, j)}")
        if surface[-1][-1] != 1:
            raise ValueError(f"Missing saturation point for {label}")
        templates[label] = {"reference_model": name, "source_path": profile["source_path"],
                            "source_sha256": profile["source_sha256"], "fractions": surface}

    legacy = {}
    for row in load_rows(SOURCES["legacy"]):
        family = row["model_name"]
        cost = {"cpu_seconds_per_sample": float(row["cpu_seconds_per_unit"])
                * int(row["effective_units_per_gpu_sample"]), "evidence": row["cost_evidence"]}
        if legacy.setdefault(family, cost) != cost:
            raise ValueError(f"Inconsistent original workload cost for {family}")

    return {
        "sources": {key: {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
                    for key, path in SOURCES.items()},
        "arena_commit": read_json(DATA / "experiment.json")["arena_commit"],
        "synergy_commit": external["source_commit"],
        "gpu_reference_evidence": "official_optimal_scalar",
        "candidate_evidence": "Arena estimates by PP,DP,MP; anchored column is semi-synthetic",
        "host_evidence": "Synergy artifact response shape; transfer to Arena workloads is synthetic",
        "optimal": list(optimal.values()),
        "parallel_candidates": groups,
        "coverage": {"optimal": len(optimal), "exact_intersection": len(estimates),
                     "groups": len(groups), "candidates": sum(len(g["candidates"]) for g in groups),
                     "rejected_estimate_rows": dict(rejected), "excluded_groups": dict(rejected_groups)},
        "legacy": legacy,
        "cpu_per_gpu": cpu_points,
        "ram_gb_per_gpu": memory_points,
        "templates": templates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=CATALOG)
    args = parser.parse_args()
    catalog = make_catalog()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, catalog)
    coverage = catalog["coverage"]
    print(f"{coverage['optimal']} optimal records, {coverage['groups']} groups, {coverage['candidates']} candidates")


if __name__ == "__main__":
    main()
