"""Recompute Task 3.2 execution and counterfactual equal shares from final placements."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from math import isclose, isfinite
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import load_run
from task3_1_audit import audit_rows, require

ORACLE = ROOT / "results/task3_0/runs/c6_s2901"
SPEC = Path("resources/sim_cluster_spec.json")
ARENA = ROOT / "repos/arena"
if not (ARENA / SPEC).is_file():
    ARENA = ROOT.parent / "hetero-arena/repos/arena"
EPS = 1e-8
FIXED = {"host_rank", "queue_only", "share", "retry_only"}
POLICIES = FIXED | {"cpu_only", "joint", "joint_queue", "joint_retry", "reserve_retry"}
PHASES = ("early", "middle", "busy", "drain")
COUNTS = ("rounds", "node_rounds", "multi_job_node_rounds", "job_rounds", "gpu_rounds",
          "cpu_changed_job_rounds", "ram_changed_job_rounds", "faster_job_rounds",
          "slower_job_rounds", "ram_gain_job_rounds", "ram_loss_job_rounds",
          "ram_gain_and_faster_job_rounds", "normalized_rate", "normalized_equal_rate",
          "normalized_ram_delta", "cpu_above_share", "ram_gb_above_share")
PEAKS = ("peak_cpu_fraction", "peak_ram_fraction", "peak_gpu_fraction")


def phase(index, submitted):
    if index >= submitted:
        return "drain"
    return "busy" if index >= 960 else "early" if index < 240 else "middle"


class HostAudit:
    """Check actual allocations and independently evaluate two same-placement controls.

    All three rates use the frozen GPU oracle. The RAM-only counterfactual
    restores equal RAM and holds allocated CPU fixed, even on different nodes.
    Statistics count scheduled jobs per interval and exclude the tuning charge.
    The separate job ledger checks the exact tuning charge and remaining work.
    """
    def __init__(self, run, nodes, catalog, rates):
        m = run.manifest
        self.policy = m["policy"]
        require(self.policy in POLICIES and m["input_map"] == "cards", "Unexpected host policy or input map")
        self.host = HostModel(catalog, "share", m["cpu"], m["ram"], m["input_map"])
        self.nodes = nodes
        self.jobs = run.jobs
        self.rates = rates
        self.submitted = m["rounds"]
        self.cores = set(catalog["cpu_per_gpu"])
        self.memory = set(catalog["ram_gb_per_gpu"])
        self.cpu_min, self.ram_min = min(self.cores), min(self.memory)
        self.stats = {p: Counter() for p in PHASES}
        self.low = {p: float("inf") for p in PHASES}
        self.check = lru_cache(maxsize=32768)(self._check)

    def _check(self, name, gpu, allocation):
        """Cache by the complete local allocation and occupancy, never by job alone."""
        rec = self.jobs[name]
        width = allocation[0][1]
        size = len(allocation)
        key = f"{size}_{gpu}_{size}_n_{width}_d"
        gpu_rate, exact = self.rates[rec["model_key"]][key]
        actual, shared, equal_ram = [], [], []
        cpu_changed = ram_changed = False
        cores = memory = 0.
        for node, cards, cpu, ram, used in allocation:
            kind, capacity = self.nodes[node]
            require(kind == gpu and cards == width, "Heterogeneous or uneven layout")
            c0, m0 = self.host.node_share(capacity, used, cards)
            dc, dm = abs(cpu - c0) > EPS, abs(ram - m0) > EPS
            require(not dc or self.policy not in FIXED, "Forbidden CPU reassignment")
            require(not dm or self.policy not in FIXED | {"cpu_only"}, "Forbidden RAM reassignment")
            require(cpu / cards >= self.cpu_min - 1e-9 and ram / cards >= self.ram_min - 1e-9,
                    "Allocation below measured range")
            require((not dc or cpu / cards in self.cores) and (not dm or ram / cards in self.memory),
                    "Reassigned share outside measured grid")
            cpu_changed |= dc
            ram_changed |= dm
            cores += max(0., cpu - c0)
            memory += max(0., ram - m0)
            actual.append((node, cards, cpu, ram))
            shared.append((node, cards, c0, m0))
            equal_ram.append((node, cards, cpu, m0))
        rate = min(gpu_rate, self.host.limit(rec, actual))
        base = min(gpu_rate, self.host.limit(rec, shared)) if cpu_changed or ram_changed else rate
        ram_base = min(gpu_rate, self.host.limit(rec, equal_ram)) if ram_changed else rate
        require(rate + EPS >= .8 * base > 0, "Actual rate below 80% of equal sharing")
        reference = rec["input_iter"] * rec["batch"] / rec["reference_seconds"]
        return (gpu_rate, "exact" if exact else "native_fallback", rate, base, ram_base,
                cpu_changed, ram_changed, cores, memory, reference, width * size)

    def observe(self, row):
        p = phase(row["round"], self.submitted)
        stats = self.stats[p]
        stats["rounds"] += 1
        totals = {}
        for item in row["running"]:
            seen = set()
            for node, k, c, m in item["nodes"]:
                require(node in self.nodes and node not in seen, "Unknown or duplicated node")
                require(type(k) is int and k > 0 and isfinite(c) and isfinite(m) and c > 0 and m > 0,
                        "Invalid CPU, RAM or card count")
                seen.add(node)
                v = totals.setdefault(node, [0, 0., 0., 0, False])
                v[0] += k
                v[1] += c
                v[2] += m
                v[3] += 1
                v[4] |= len(item["nodes"]) > 1
            require(seen, "Empty placement")
        stats["node_rounds"] += len(totals)
        for node, (k, c, m, count, _) in totals.items():
            cap = self.nodes[node][1]
            require(k <= cap and c <= cap * self.host.cpu + EPS and m <= cap * self.host.ram + EPS,
                    f"Node budget exceeded on {node} at round {row['round']}")
            stats["multi_job_node_rounds"] += count > 1
            stats["peak_cpu_fraction"] = max(stats["peak_cpu_fraction"], c / (cap * self.host.cpu))
            stats["peak_ram_fraction"] = max(stats["peak_ram_fraction"], m / (cap * self.host.ram))
            stats["peak_gpu_fraction"] = max(stats["peak_gpu_fraction"], k / cap)

        for item in row["running"]:
            bundle = tuple((n, k, c, m, totals[n][0]) for n, k, c, m in item["nodes"])
            (gpu, evidence, rate, base, ram_base, dc, dm, cores, memory,
             ref, cards) = self.check(item["job"], item["gpu"], bundle)
            require(isclose(gpu, item["gpu_samples_per_s"], rel_tol=1e-11, abs_tol=1e-11)
                    and item["evidence"] == evidence, "Inconsistent GPU speed or evidence")
            require(isclose(rate, item["effective_samples_per_s"], rel_tol=1e-11, abs_tol=1e-11),
                    "Inconsistent effective throughput")
            stats["job_rounds"] += 1
            stats["gpu_rounds"] += cards
            stats["normalized_rate"] += rate / ref
            stats["normalized_equal_rate"] += base / ref
            self.low[p] = min(self.low[p], rate / base)
            if dc or dm:
                require(all(not totals[n][4] for n, *_ in bundle),
                        "Reallocation on a node with a distributed job")
                require(all(totals[n][3] > 1 for n, *_ in bundle), "Reallocation without peers")
                stats["cpu_changed_job_rounds"] += dc
                stats["ram_changed_job_rounds"] += dm
                stats["cpu_above_share"] += cores
                stats["ram_gb_above_share"] += memory
                stats["faster_job_rounds"] += rate > base + EPS
                stats["slower_job_rounds"] += rate + EPS < base
                stats["ram_gain_job_rounds"] += rate > ram_base + EPS
                stats["ram_loss_job_rounds"] += rate + EPS < ram_base
                stats["ram_gain_and_faster_job_rounds"] += rate > max(ram_base, base) + EPS
                stats["normalized_ram_delta"] += (rate - ram_base) / ref

    def verify(self, rows):
        for row in rows:
            self.observe(row)
            yield row

    def summary(self):
        result = {}
        for p in ("all", *PHASES):
            keys = PHASES if p == "all" else (p,)
            s = {k: sum(self.stats[w][k] for w in keys) for k in COUNTS}
            s.update({k: max(self.stats[w][k] for w in keys) for k in PEAKS})
            s["min_speed_ratio"] = min(self.low[w] for w in keys) if s["job_rounds"] else None
            base = s["normalized_equal_rate"]
            s["normalized_rate_gain_pct"] = 100 * (s["normalized_rate"] / base - 1.) if base else None
            result[p] = s
        return result


def audit(path, arena=ARENA, oracle=ORACLE):
    path = Path(path)
    run = load_run(path)
    m = run.manifest
    source = read_json(oracle / "run.json")
    require(all(m[k] == source[k] for k in ("arena_commit", "arena_db_sha256", "topology_sha256",
                                             "catalog_sha256", "trace_sha256")), "GPU oracle source mismatch")
    require(digest(arena / SPEC) == m["topology_sha256"] and digest(CATALOG) == m["catalog_sha256"],
            "Input data changed")
    require(not run.metrics["gpu_runtime_modules"], "Unexpected GPU runtime")
    swaps = read_json(path / "swap_events.json")
    require(len(swaps) == run.guards and all(e["unchanged"] and e["line"] == 835 for e in swaps),
            "Unverified swap exception")
    lookup = oracle / "gpu_rates.json"
    host = HostAudit(run, topology(arena / SPEC), read_json(CATALOG), read_json(lookup))
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        ledger = audit_rows(run, host.verify(map(json.loads, stream)))
    scopes = host.summary()
    require(scopes["all"]["job_rounds"] == ledger["active_job_rounds"], "Missing active jobs")
    return dict(run=run.name, **ledger, scopes=scopes, policy=m["policy"], cpu=m["cpu"], ram=m["ram"],
                seed=m["seed"], swap_exceptions=run.guards, gpu_rates_sha256=digest(lookup),
                stderr_bytes=(path / "stderr.log").stat().st_size, budget_violations=0, rate_mismatches=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=ROOT / "results/task3_2/runs")
    p.add_argument("--out", type=Path, default=ROOT / "results/task3_2/audit.json")
    p.add_argument("--arena", type=Path, default=ARENA)
    args = p.parse_args()
    runs = [audit(path, args.arena) for path in sorted(args.runs.iterdir()) if path.is_dir()]
    require(runs, "No runs to audit")
    write_json(args.out, dict(runs=runs, jobs=sum(r["jobs"] for r in runs),
                              rounds=sum(r["rounds"] for r in runs)))


if __name__ == "__main__":
    main()
