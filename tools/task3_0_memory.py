"""Paired host-memory sensitivity on frozen Arena placements, without scheduling."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import islice
import json
from math import isclose, isfinite
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel


CPU = 12
RAM = (62.5, 125)
POLICIES = ("prop", "share")
DEFAULT = [ROOT / "results/task2_9/runs" / f"c6_mix50_s{s}_prop" for s in (2901, 2902, 2903)]
OUT = ROOT / "results/task3_0/memory/low"
SPEC = Path("resources/sim_cluster_spec.json")
TOPOLOGY = ROOT / "repos/arena" / SPEC
if not TOPOLOGY.is_file():
    TOPOLOGY = ROOT.parent / "hetero-arena/repos/arena" / SPEC


def paired_hosts(catalog, policy):
    # The full Share rule would give extra CPU on partially occupied nodes.
    # Check equivalence when pinning CPU and varying RAM alone.
    if policy not in POLICIES:
        raise ValueError(policy)
    i = catalog["cpu_per_gpu"].index(CPU)
    if tuple(catalog["ram_gb_per_gpu"][:2]) != RAM:
        raise ValueError("Expected 62.5 and 125 GB as the first two supported points")
    for template in catalog["templates"].values():
        rows = template["fractions"][i:]
        if any(row != rows[0] for row in rows) or len(set(rows[0][1:])) != 1:
            raise ValueError("Expected flat responses above 12 cores and 125 GB")
    return [HostModel(catalog, policy, CPU, gb, "cards") for gb in RAM]


def paired_rates(hosts, record, running, nodes, occupied):
    """Return the two data ceilings on the same placement, with CPU pinned."""
    limits = []
    for host in hosts:
        bundle = []
        for node, cards, *_ in running["nodes"]:
            gpu, capacity = nodes[node]
            if gpu != running["gpu"]:
                raise ValueError(f"GPU type does not match {node}")
            _, ram = host.node_share(capacity, occupied[node], cards)
            bundle.append((node, cards, CPU * cards, ram))
        limits.append(host.limit(record, bundle))
    return limits


def fits_low_budget(running, nodes, occupied):
    """Can this job alone reach 125 GB on every card while peers keep 62.5?

    Only a necessary condition for joint gains. Spare memory may be counted
    repeatedly by jobs sharing a node, which makes the total an upper bound.
    """
    return all(nodes[node][1] - occupied[node] >= cards for node, cards, *_ in running["nodes"])


def contribution(cards, gpu, low, high, fits):
    """Track the full population, changes hidden by G, and residual data limits."""
    if not (cards > 0 and 0 < low <= high and gpu > 0 and isfinite(gpu) and isfinite(high)):
        raise ValueError("Invalid resource limits or GPU rate")
    a, b = min(1., low / gpu), min(1., high / gpu)
    moved = not isclose(low, high, rel_tol=1e-9)
    gain = not isclose(a, b, rel_tol=1e-9)
    return Counter(job_rounds=1, gpu_rounds=cards,
                   raised_supply_gpu_rounds=cards * moved,
                   masked_by_gpu_rounds=cards * (moved and not gain),
                   improved_job_rounds=int(gain), improved_gpu_rounds=cards * gain,
                   limited_low_gpu_rounds=cards * (a < 1 - 1e-9),
                   limited_high_gpu_rounds=cards * (b < 1 - 1e-9),
                   fits_low_budget_gain_gpu_rounds=cards * (fits and gain),
                   fits_low_budget_gain_sum=cards * (b - a) if fits else 0.,
                   normalized_low_sum=a * cards, normalized_high_sum=b * cards)


def summarize(total):
    count = total["gpu_rounds"]
    if not count:
        raise ValueError("No running jobs in the requested window")
    if total["raised_supply_gpu_rounds"] != total["masked_by_gpu_rounds"] + total["improved_gpu_rounds"]:
        raise ValueError("Inconsistent denominator")
    low = 100 * total["normalized_low_sum"] / count
    high = 100 * total["normalized_high_sum"] / count
    return {**total, "improved_gpu_rounds_pct": 100 * total["improved_gpu_rounds"] / count,
            "same_budget_upper_bound_pp": 100 * total["fits_low_budget_gain_sum"] / count,
            "normalized_low_pct": low, "normalized_high_pct": high, "gain_pp": high - low}


def replay(path, start, stop, catalog, nodes, provenance):
    records = read_json(path / "jobs.json")
    jobs = {job["job"]: job for job in records}
    if len(records) != len(jobs):
        raise ValueError("Duplicated job identifiers")
    source = path / "rounds.jsonl.gz"
    manifest = path / "run.json"
    metadata = read_json(manifest) if manifest.is_file() else {}
    for key in ("catalog_sha256", "topology_sha256", "arena_commit"):
        if key in metadata and metadata[key] != provenance[key]:
            raise ValueError(f"Source mismatch in {key}")
    if metadata.get("input_map", "cards") != "cards":
        raise ValueError("Use card-sharded source runs")
    hosts = {policy: paired_hosts(catalog, policy) for policy in POLICIES}
    accum = {policy: defaultdict(Counter) for policy in POLICIES}
    observed = set()
    gpu_rounds = pending_rounds = 0
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for idx, line in enumerate(islice(stream, stop)):
            row = json.loads(line)
            if row["round"] != idx:
                raise ValueError(f"Source must be continuous from round 0, expected {idx}")
            if idx < start:
                continue
            pending_rounds += bool(row["pending"])
            running = row["running"]
            if len({job["job"] for job in running}) != len(running):
                raise ValueError(f"Repeated job in round {idx}")
            occupied = Counter()
            for entry in running:
                for node, cards, *_ in entry["nodes"]:
                    occupied[node] += cards
            gpu_rounds += sum(occupied.values())
            for entry in running:
                name = entry["job"]
                rec = jobs[name]
                if rec["template"] not in catalog["templates"]:
                    raise ValueError(f"Unsupported template for {name}")
                observed.add(name)
                cards = sum(node[1] for node in entry["nodes"])
                fits = fits_low_budget(entry, nodes, occupied)
                exact = (entry["evidence"] == "exact" and
                         rec["reference_source"] == "requested_official_exact")
                for policy, pair in hosts.items():
                    low, high = paired_rates(pair, rec, entry, nodes, occupied)
                    point = contribution(cards, entry["gpu_samples_per_s"], low, high, fits)
                    for key in ("all", rec["template"], "strict" if exact else "other_lookup", name):
                        accum[policy][key].update(point)
        if not observed or idx + 1 != stop:
            raise ValueError("Empty or truncated replay")

    result = {"run": path.name, "jobs_sha256": digest(path / "jobs.json"),
              "rounds_sha256": digest(source), "manifest_sha256": digest(manifest) if manifest.is_file() else None,
              "jobs_in_source": len(jobs), "running_jobs_seen": len(observed),
              "pending_rounds": pending_rounds, "gpu_rounds": gpu_rounds,
              "gpu_allocation_pct": 100 * gpu_rounds / ((stop - start) * sum(n for _, n in nodes.values()))}
    rows = []
    for policy, groups in accum.items():
        if groups["all"]["gpu_rounds"] != gpu_rounds:
            raise ValueError("GPU-round total mismatch")
        stats = {key: summarize(total) for key, total in groups.items() if key not in observed}
        stats["improved_jobs"] = sum(groups[name]["improved_job_rounds"] > 0 for name in observed)
        stats["node_lookups"] = [dict(host.lookups) for host in hosts[policy]]
        result[policy] = stats
        for name in sorted(observed):
            rows.append({"run": path.name, "policy": policy, "job": name,
                         "template": jobs[name]["template"], **summarize(groups[name])})
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=DEFAULT)
    parser.add_argument("--topology", type=Path, default=TOPOLOGY)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=240, help="First excluded round")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.start < 0 or args.start >= args.stop or len({p.name for p in args.runs}) != len(args.runs):
        parser.error("Provide a valid [start, stop) and runs with distinct names")
    catalog, nodes = read_json(CATALOG), topology(args.topology)
    results = {"start": args.start, "stop_exclusive": args.stop, "cpu_per_active_gpu": CPU,
               "ram_gb_per_installed_gpu": RAM, "scope": "fixed-placement speed only, no JCT",
               "input_map": "cards", "arena_commit": catalog["arena_commit"],
               "catalog_sha256": digest(CATALOG), "topology_sha256": digest(args.topology),
               "analyzer_sha256": digest(Path(__file__)),
               "host_model_sha256": digest(ROOT / "tools/task2_9_simulate.py"), "runs": []}
    all_rows = []
    for path in args.runs:
        result, rows = replay(path, args.start, args.stop, catalog, nodes, results)
        results["runs"].append(result)
        all_rows.extend(rows)
        print(path.name, {policy: round(result[policy]["all"]["gain_pp"], 5) for policy in POLICIES})
    write_json(args.out / "summary.json", results)
    with (args.out / "jobs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
