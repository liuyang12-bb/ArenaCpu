"""Task 3.7B. Offline one-round placement opportunities on verified Preview ledgers.

Each round is independently reset to the recorded state. No candidate is executed
and no hypothetical progress is carried into the next round.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import combinations
from math import fsum, isclose
from pathlib import Path
import gzip
from typing import NamedTuple

import numpy as np

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import load_run, signature
from task3_1_audit import require
from task3_2_allocate import Planner
from task3_2_validate import code
from task3_3_load import write_csv
from task3_4_audit import loads


EPS = 1e-7
# Units are reference seconds per CPU core. Every nonnegative price gives an
# upper bound. Taking the minimum tightens the bound without assuming a fit.
PRICES = (0, 0.5, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
          30, 32, 34, 36, 38, 40, 45, 50, 60, 70, 80, 90, 100, 125, 150, 200, 300)
GROUP = ("mix", "load", "cpu")
SCOPES = ("all", "submission", "drain")
# Volumes in reference seconds, normalized to the actual work of *all* jobs.
GAINS = ("cpu_only", "ram_only", "joint_ceiling", "gpu_only", "pool_upper",
         "local_pool_upper", "free", "paid", "safe", "free_upper", "paid_upper",
         "greedy_paid", "greedy_free", "greedy_safe", "paid_one")
COUNTS = ("rounds", "active_rounds", "active_job_rounds", "multi_job_nodes", "busy_nodes",
          "host_limited", "cpu_liftable", "ram_liftable", "movable_job_rounds",
          "cpu_imbalance", "ram_imbalance", "migrations", "swaps",
          "free_positive", "paid_positive", "safe_positive", "paid_rounds",
          "paid_moves", "paid_swaps", "paid_harmed", "paid_affected")


def charge(cards):
    return min(10 * cards, 40)


class Job(NamedTuple):
    name: str
    gpu: str
    spec: tuple  # cards, host template, K per requested card, GPU samples/s
    time: int
    work: float
    ref: float
    current: float
    base: float

    def progress(self, rate, move=False):
        seconds = self.time - (charge(self.spec[0]) if move else 0)
        return min(self.work, rate * seconds) / self.ref


def job_state(row, rec):
    cards = sum(a[1] for a in row["nodes"])
    spec = (cards, rec["template"], rec["k_samples_per_s"] / rec["requested_gpus"], row["gpu_samples_per_s"])
    ref = rec["batch"] * rec["input_iter"] / rec["reference_seconds"]
    work = row["remaining_iterations"] * rec["batch"]
    seconds = 300 - (charge(cards) if row["changed"] else 0)
    rate = row["effective_samples_per_s"]
    return Job(row["job"], row["gpu"], spec, seconds, work, ref, rate, min(work, rate*seconds) / ref)


class Envelope:
    """Relax CPU constraints at fixed prices, pool cache within a GPU family.

    For each job, maximize progress minus the CPU price times total cores for
    each of the two distinct cache levels. The high level costs one additional
    62.5 GB per GPU. Fractionally upgrading the most valuable cards relaxes
    the per-job all-or-nothing choice. Add back the priced CPU budget.

    This also bounds distributed placements. For split jobs the bottleneck
    progress is <= the card-weighted mean of per-node progress computed as if
    that node's per-card quota applied everywhere. Rounding quotas down to table
    rows leaves those modeled rates unchanged and can only reduce budget use.
    Their convex mixture is feasible for this relaxation. No inter-type loans.
    """
    def __init__(self, catalog, cpu, ram):
        self.cpu = cpu
        self.cores = np.asarray(catalog["cpu_per_gpu"], dtype=float)
        self.prices = np.asarray(PRICES, dtype=float)
        self.cost = self.prices[:, None, None] * self.cores
        require(ram == 62.5 and catalog["ram_gb_per_gpu"][:2] == [62.5, 125], "Unexpected memory grid")
        self.tables = {}
        for name, item in catalog["templates"].items():
            t = np.asarray(item["fractions"], dtype=float)
            require(np.all(t[:, 1:] == t[:, 1:2]) and np.all(np.diff(t, axis=0) >= 0)
                    and np.all(t[:, 1] >= t[:, 0]), "Unsupported host response grid")
            self.tables[name] = t[:, :2].T

    @lru_cache(maxsize=16384)
    def values(self, spec, seconds, ref):
        cards, name, k, gpu = spec
        return np.minimum(gpu, self.tables[name] * (cards*k)) * seconds / ref

    @lru_cache(maxsize=16384)
    def uncapped(self, spec, seconds, ref):
        return (self.values(spec, seconds, ref) - self.cost * spec[0]).max(axis=2)

    def curve(self, job):
        values = self.values(job.spec, job.time, job.ref)
        if job.work/job.ref >= values[1, -1]:
            return self.uncapped(job.spec, job.time, job.ref)
        return (np.minimum(values, job.work/job.ref) - self.cost * job.spec[0]).max(axis=2)

    def upper(self, group, capacity):
        widths = [j.spec[0] for j in group]
        spare = capacity - sum(widths)
        require(spare >= 0, "Infeasible pool")
        if not group:
            return 0.
        scores = np.array([self.curve(j) for j in group])
        bounds = scores[:, :, 0].sum(axis=0) + self.prices * (capacity*self.cpu)
        if spare > 0:
            increments = (scores[:, :, 1] - scores[:, :, 0]) / np.asarray(widths)[:, None]
            by_card = np.repeat(increments, widths, axis=0)
            by_card.sort(axis=0)
            bounds += by_card[-spare:].sum(axis=0)
        return float(min(bounds))


class Edge(NamedTuple):
    a: str
    b: str
    send: str
    receive: str  # empty string for one-way migration
    free: float
    paid: float
    harmed: int
    affected: int


def matching(edges, key):
    """Construct a conflict-free witness and bound the best disjoint pair set."""
    selected, used, incident = [], set(), {}
    for edge in sorted(edges, key=lambda item: -getattr(item, key)):
        gain = getattr(edge, key)
        if gain <= EPS:
            break
        incident.setdefault(edge.a, gain)
        incident.setdefault(edge.b, gain)
        if edge.a not in used and edge.b not in used:
            selected.append(edge)
            used.update((edge.a, edge.b))
    # Each matched edge contributes to exactly two distinct endpoint maxima.
    return selected, fsum(incident.values()) / 2


def exact_matching(edges, key):
    """Optimize disjoint pairs in each connected component (at most 16 nodes by design).

    A node is either unused or matched to exactly one neighbour. Parallel actions
    touch the same two nodes, so only the best for this objective can be useful.
    """
    adj = defaultdict(dict)
    for edge in edges:
        value = getattr(edge, key)
        if value <= EPS:
            continue
        a, b = edge.a, edge.b
        if b not in adj[a] or value > adj[a][b][0]:
            adj[a][b] = adj[b][a] = (value, edge)

    def component(nodes):
        order = sorted(nodes, key=lambda u: (len(adj[u]), u))
        bit = {u: 1 << i for i, u in enumerate(order)}
        graph = {bit[u]: [(bit[v], w, e) for v, (w, e) in adj[u].items()] for u in order}
        plan = {}

        @lru_cache(maxsize=None)
        def optimum(mask):
            if not mask:
                return 0.
            u = mask & -mask
            rest = mask ^ u
            best = optimum(rest)
            for v, w, edge in graph[u]:
                if rest & v:
                    total = w + optimum(rest ^ v)
                    if total > best:
                        best = total
                        plan[mask] = v, edge
            return best

        mask = (1 << len(nodes)) - 1
        optimum(mask)
        chosen = []
        while mask:
            v, edge = plan.get(mask, (0, None))
            if edge:
                chosen.append(edge)
            mask = (mask & (mask - 1)) ^ v
        optimum.cache_clear()
        return chosen

    seen, selected = set(), []
    for first in adj:
        if first in seen:
            continue
        group, todo = {first}, [first]
        while todo:
            u = todo.pop()
            for v in adj[u]:
                if v not in group:
                    group.add(v)
                    todo.append(v)
        seen.update(group)
        selected.extend(component(group))
    return selected


def disjoint(edges):
    harmless = [x for x in edges if not x.harmed]
    gs, _ = matching(harmless, "paid")
    gp, upper_paid = matching(edges, "paid")
    gf, upper_free = matching(edges, "free")
    safe = exact_matching(harmless, "paid")
    paid = exact_matching(edges, "paid")
    free = exact_matching(edges, "free")
    for witness, optimum, key in ((gs, safe, "paid"), (gp, paid, "paid"), (gf, free, "free")):
        require(len({n for e in optimum for n in (e.a, e.b)}) == 2*len(optimum) and
                fsum(getattr(e, key) for e in witness) <= fsum(getattr(e, key) for e in optimum)+EPS,
                "Incorrect matching")
    return dict(safe=fsum(x.paid for x in safe), paid=fsum(x.paid for x in paid),
                free=fsum(x.free for x in free), free_upper=upper_free, paid_upper=upper_paid,
                greedy_paid=fsum(x.paid for x in gp), greedy_free=fsum(x.free for x in gf),
                greedy_safe=fsum(x.paid for x in gs), paid_one=gp[0].paid if gp else 0.,
                paid_rounds=int(bool(paid)), paid_moves=sum(not e.receive for e in paid),
                paid_swaps=sum(bool(e.receive) for e in paid),
                paid_harmed=sum(e.harmed for e in paid), paid_affected=sum(e.affected for e in paid)), paid


def node_pairs(nodes, occupants, jobs, excluded):
    """Every ordered migration and every equal-width exchange once."""
    groups = defaultdict(list)
    for node, (gpu, capacity) in nodes.items():
        if node in excluded:
            continue
        ids = tuple(sorted(occupants.get(node, ())))
        spare = capacity - sum(jobs[i].spec[0] for i in ids)
        require(spare >= 0, "Overloaded node")
        groups[gpu].append((node, ids, spare))
    for group in groups.values():
        for (a, left, left_space), (b, right, right_space) in combinations(group, 2):
            for j in left:
                width = jobs[j].spec[0]
                if width <= right_space:
                    yield a, b, left, right, j, ""
                for k in right:
                    if jobs[k].spec[0] == width:
                        yield a, b, left, right, j, k
            for k in right:
                if jobs[k].spec[0] <= left_space:
                    yield b, a, right, left, k, ""


class Audit:
    def __init__(self, catalog, nodes, cpu, ram):
        self.host = HostModel(catalog, "share", cpu, ram, "cards")
        self.planner = Planner(catalog, cpu, ram, True)
        self.envelope = Envelope(catalog, cpu, ram)
        self.cpu_max = catalog["cpu_per_gpu"][-1]
        self.ram_max = catalog["ram_gb_per_gpu"][-1]
        self.nodes = nodes
        self.capacities = Counter()
        for gpu, capacity in nodes.values():
            self.capacities[gpu] += capacity

    @lru_cache(maxsize=16384)
    def local_rates(self, capacity, specs):
        if not specs:
            return ()
        plan = self.planner.solve(capacity, specs)
        require(sum(s[0] for s in specs) <= capacity and sum(c for c, _ in plan) <= self.host.cpu*capacity+EPS
                and sum(m for _, m in plan) <= self.host.ram*capacity+EPS, "Candidate overspend")
        return tuple(self.planner.rate(s, *q) for s, q in zip(specs, plan, strict=True))

    def actions(self, jobs, occupants, excluded, stats):
        # The same node composition is shared by many pair trials in this round.
        @lru_cache(maxsize=None)
        def side(capacity, ids, newcomer):
            chosen = tuple(sorted((*ids, newcomer))) if newcomer else ids
            rates = self.local_rates(capacity, tuple(jobs[i].spec for i in chosen))
            free = paid = 0.
            harmed = 0
            for key, rate in zip(chosen, rates, strict=True):
                j = jobs[key]
                free += j.progress(rate) - j.base
                delta = j.progress(rate, key == newcomer) - j.base
                paid += delta
                harmed += delta < -EPS
            return free, paid, harmed

        options = []
        for a, b, left, right, send, receive in node_pairs(self.nodes, occupants, jobs, excluded):
            stats["swaps" if receive else "migrations"] += 1
            x = side(self.nodes[a][1], tuple(i for i in left if i != send), receive)
            y = side(self.nodes[b][1], tuple(i for i in right if i != receive), send)
            free, paid, harmed = x[0]+y[0], x[1]+y[1], x[2]+y[2]
            if free <= EPS:
                continue
            stats["free_positive"] += 1
            stats["paid_positive"] += paid > EPS
            stats["safe_positive"] += paid > EPS and not harmed
            options.append(Edge(a, b, send, receive, free, paid, harmed, len(left)+len(right)))
        side.cache_clear()
        return disjoint(options)

    def ceilings(self, job, allocations, stats):
        def lifted(axis):
            quota = [(n, w, self.cpu_max*w if axis == 0 else c, self.ram_max*w if axis == 1 else r)
                     for n, w, c, r in allocations]
            return job.progress(min(job.spec[3], self.host.limit(self.records[job.name], quota))) - job.base

        stats["host_limited"] += job.current < job.spec[3] - EPS
        for i, axis in enumerate(("cpu", "ram")):
            gain = lifted(i)
            require(gain >= -EPS, "Invalid saturation")
            stats[axis+"_only"] += max(0., gain)
            stats[axis+"_liftable"] += gain > EPS
        cards = job.spec[0]
        max_rate = self.planner.rate(job.spec, self.cpu_max*cards, self.ram_max*cards)
        stats["joint_ceiling"] += job.progress(max_rate) - job.base
        stats["gpu_only"] += job.progress(job.spec[3]) - job.base

    def imbalance(self, jobs, occupants, excluded, actual, stats):
        # A donor's releasable capacity on one axis is computed holding its
        # other axis fixed. A receiver may need more than its own node can free.
        # These counts are diagnostics. They cannot be summed as transferable supply.
        for axis, grid, budget in ((0, self.planner.cores, self.host.cpu),
                                   (1, self.planner.memory, self.host.ram)):
            slack = {}
            short = {}
            for node, (gpu, cap) in self.nodes.items():
                if node in excluded:
                    continue
                available = cap*budget
                for key in occupants.get(node, ()):
                    job = jobs[key]
                    width, _, _, _ = job.spec
                    _, _, c, r = actual[key][0]
                    def rate(q):
                        return self.planner.rate(job.spec, q*width if axis == 0 else c,
                                                 r if axis == 0 else q*width)
                    minimum = next(q for q in grid if rate(q) >= job.current-EPS) * width
                    available -= minimum
                    if job.progress(rate(grid[-1])) > job.base+EPS:
                        first = next(q for q in grid if job.progress(rate(q)) > job.base+EPS)
                        short[key] = (node, gpu, first*width-minimum)
                require(available >= -EPS, "Invalid spare budget")
                slack[node] = available
            for node, gpu, need in short.values():
                if slack[node] + EPS < need and any(gpu == self.nodes[n][0] and v+EPS >= need
                                                    for n, v in slack.items() if n != node):
                    stats["cpu_imbalance" if axis == 0 else "ram_imbalance"] += 1


    def inspect(self, row, records):
        stats = Counter(rounds=1, active_rounds=int(bool(row["running"])))
        self.records = records
        occupants = defaultdict(list)
        excluded, jobs, actual = set(), {}, {}
        group = defaultdict(list)
        for item in row["running"]:
            key = item["job"]
            j = jobs[key] = job_state(item, records[key])
            actual[key] = item["nodes"]
            group[j.gpu].append(j)
            for node, _, _, _ in actual[key]:
                occupants[node].append(key)
                if len(actual[key]) > 1:
                    excluded.add(node)
            stats["active_job_rounds"] += 1
            stats["baseline"] += j.base
            self.ceilings(j, actual[key], stats)
        require(len(jobs) == stats["active_job_rounds"], "Duplicate active job")
        stats["busy_nodes"] = len(occupants)
        stats["multi_job_nodes"] = sum(len(ids) > 1 for ids in occupants.values())
        remaining = self.capacities.copy()
        local = defaultdict(list)
        for node in excluded:
            kind, cap = self.nodes[node]
            remaining[kind] -= cap
        for node, ids in occupants.items():
            if node in excluded:
                continue
            kind, cap = self.nodes[node]
            ordered = [jobs[k] for k in sorted(ids)]
            rates = self.local_rates(cap, tuple(j.spec for j in ordered))
            for j, rate in zip(ordered, rates, strict=True):
                require(j.gpu == kind and isclose(rate, j.current, rel_tol=1e-10, abs_tol=EPS),
                        "Existing single-node contracts disagree with the frozen allocation method")
            local[kind].extend(ordered)
            stats["movable_job_rounds"] += len(ordered)
        for kind, items in group.items():
            base = fsum(j.base for j in items)
            gain = self.envelope.upper(items, self.capacities[kind]) - base
            stats["pool_upper"] += gain
            if remaining[kind] == self.capacities[kind]:
                stats["local_pool_upper"] += gain
            else:
                subset = local[kind]
                stats["local_pool_upper"] += self.envelope.upper(subset, remaining[kind]) - fsum(j.base for j in subset)
        if jobs:
            self.imbalance(jobs, occupants, excluded, actual, stats)
            bounds, paid = self.actions(jobs, occupants, excluded, stats)
            stats.update(bounds)
        else:
            paid = []
        require(-EPS <= stats["safe"] <= stats["paid"] + EPS <= stats["free"] + 2*EPS,
                "Inconsistent cost order")
        require(stats["paid"] <= stats["paid_upper"]+EPS and stats["free"] <= stats["free_upper"]+EPS,
                "Matching bounds violated")
        require(max(stats["cpu_only"], stats["ram_only"]) <= stats["joint_ceiling"]+EPS,
                "Individual-axis ceiling above joint saturation")
        require(stats["free"] <= stats["local_pool_upper"] + EPS
                and stats["local_pool_upper"] <= stats["pool_upper"] + EPS
                and stats["pool_upper"] <= stats["joint_ceiling"]+EPS
                and stats["joint_ceiling"] <= stats["gpu_only"]+EPS,
                "A relaxation is below a feasible value")
        for k in ("free_upper", "paid_upper"):
            stats[k] = min(stats[k], max(0., stats["local_pool_upper"]))
        return stats, paid


def summarize(counts):
    out = dict(baseline_s=counts["baseline"])
    out.update({k: counts[k] for k in COUNTS})
    for k in GAINS:
        out[k+"_s"] = max(0., counts[k])
        out[k+"_pct"] = 100*out[k+"_s"]/counts["baseline"] if counts["baseline"] else None
    for k in ("cpu_imbalance", "ram_imbalance", "movable_job_rounds", "host_limited", "cpu_liftable",
              "ram_liftable"):
        out[k+"_pct"] = 100*counts[k]/counts["active_job_rounds"] if counts["active_job_rounds"] else None
    return out


def compute(path, spec, audit, catalog):
    run = load_run(path)
    m = run.manifest
    require(m["policy"] == "preview" and not m.get("capped", False)
            and m["input_map"] == "cards" and m["overhead"] == "arena"
            and digest(spec) == m["topology_sha256"] and digest(CATALOG) == m["catalog_sha256"]
            and code("task3_2_allocate") == m["allocator_sha256"], "Unsupported frozen configuration")
    monitor = Audit(catalog, topology(spec), m["cpu"], m["ram"])
    stages = {k: Counter() for k in SCOPES}
    example = {}
    with gzip.open(path/"rounds.jsonl.gz", "rb") as f:
        for index, row in enumerate(map(loads, f)):
            require(row["round"] == index, "Missing round")
            stats, moves = monitor.inspect(row, run.jobs)
            stage = "submission" if index < m["rounds"] else "drain"
            stages[stage].update(stats)
            if stats["paid"] > example.get("paid", 0):
                example = dict(round=index, paid=stats["paid"], baseline=stats["baseline"],
                               moves=[edge._asdict() for edge in moves])
    stages["all"].update(stages["submission"])
    stages["all"].update(stages["drain"])
    total = stages["all"]
    require(total["rounds"] == audit["rounds"] and total["active_job_rounds"] == audit["active_job_rounds"],
            "Incomplete ledger")
    # Reference seconds telescope to the fixed input work after a full drain.
    require(isclose(total["baseline"], fsum(j["reference_seconds"] for j in run.jobs.values()),
                    rel_tol=1e-8, abs_tol=1e-4), "Nonconserved normalized service")
    return dict(stages=stages, example=example)


def check_one(item, base, frozen, fresh):
    path, spec, audit = item
    sources = {k: digest(path / k) for k in ("run.json", "metrics.json", "jobs.json", "rounds.jsonl.gz")}
    require(all(audit["artifact_sha256"][k] == v for k, v in sources.items())
            and audit["freeze_sha256"] == frozen and not audit["budget_violations"]
            and not audit["rate_mismatches"], "Changed or unverified execution ledger")
    meta = read_json(path/"run.json")
    require(meta["topology_sha256"] == digest(spec) and meta["catalog_sha256"] == digest(CATALOG)
            and meta["freeze_sha256"] == frozen and signature(audit, (*GROUP, "seed", "capped", "policy"))
            == signature(meta, (*GROUP, "seed", "capped", "policy")),
            "Changed resource table")
    pins = dict(run=path.name, sources=sources, freeze_sha256=frozen,
                code={n: code(n) for n in ("task3_7_headroom", "task3_2_allocate", "task2_9_simulate",
                                            "task2_9_analyze", "task3_1_analysis")})
    dest = base/"headroom_cache"/(path.name+".json")
    if dest.is_file() and not fresh:
        old = read_json(dest)
        if old["pins"] == pins:
            return old
    result = dict(pins=pins, condition={k: meta[k] for k in (*GROUP, "seed")},
                  **compute(path, spec, audit, read_json(CATALOG)))
    write_json(dest, result)
    print("Checked", path.name, "rounds", result["stages"]["all"]["rounds"], flush=True)
    return result


def output(base, results, frozen):
    rows, details, combined = [], [], defaultdict(Counter)
    for item in results:
        labels = item["condition"]
        for scope in SCOPES:
            totals = Counter(item["stages"][scope])
            rows.append(dict(**labels, scope=scope, **summarize(totals)))
            combined[(*signature(labels, GROUP), scope)].update(totals)
        details.append(dict(**item["pins"], example=item["example"]))
    summary = [dict(zip((*GROUP, "scope"), label), **summarize(totals))
               for label, totals in sorted(combined.items())]
    write_csv(base / "headroom_runs.csv", rows)
    write_csv(base / "headroom_summary.csv", summary)
    write_json(base / "headroom.json", dict(
        freeze_sha256=frozen, audit_sha256=digest(base/"audit.json"), runs=len(results),
        policy="preview", capped=False, summaries=summary, provenance=details,
        definition="Reset to each recorded final placement. One round of additional reference service divided "
                   "by all recorded reference service. No JCT or long-run throughput inference. No sampling.",
        scopes="All includes both submission and drain. Only active jobs contribute service. Imbalance, "
               "liftable, host_limited and movable percentages use all active job-rounds.",
        costs="Keep each recorded reconfiguration cost. Paid adds min(10 * cards, 40) seconds to each moved "
              "job, even if already reconfigured. Unmoved peers pay no extra time. All work capped at remaining.",
        witnesses="Every single-node move to free slots and equal-width pair swap within GPU type. Exclude "
                  "nodes with any distributed peer. Recompute all local contracts with the frozen DP. Positive "
                  "edges optimized exactly by subset DP with no shared endpoint. Greedy is a separate check. "
                  "Paid_one allows only one action cluster-wide per round. Safe also requires no peer or target loses "
                  "work. CPU/GPU/RAM capacity feasible, without modeling the original search or migration "
                  "count limits. The example gives the largest paid witness of each run.",
        pair_upper="Positive means above 1e-7 reference seconds. At most one operation per node. "
                   "Sum of endpoint-best positive gains divided by two, "
                   "capped by the eligible-node pool bound. Not an upper bound on arbitrary global moves.",
        ceilings="CPU-only or RAM-only saturate that axis with all other logged quotas frozen. Joint saturates "
                 "both axes. GPU-only removes the host ceiling entirely. Gains overlap and cannot be added.",
        imbalance="Single-node job can gain progress on one axis but its own node lacks sufficient slack "
                  "even after all jobs shed quota at unchanged rates. Another same-GPU node could spare the "
                  "increment. Distributed nodes excluded. Counts may reuse donors. No remote loans assumed.",
        pool="Relax placement and pool per GPU type across all nodes (local_pool excludes every distributed "
             "node and keeps those jobs fixed). For each CPU price, use the best work minus core charge at "
             "each of two cache tiers, then spend remaining memory as a fractional knapsack of per-card "
             "upgrades. Add CPU budget times price and minimize over the price grid. Distributed bottleneck "
             "is bounded by the card-weighted mean of the corresponding per-node work. Fixed active set, "
             "GPU type and count, original GPU rates, remaining work and historical charges.",
        cpu_prices=list(PRICES)))


def main():
    import task3_7_matrix as matrix
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=matrix.BASE)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args()
    base = a.base.resolve()
    require(a.workers > 0, "Need positive worker count")
    frozen = digest(base/"freeze.json")
    cells = [c for c in matrix.CELLS if c.policy == "preview" and not c.capped]
    expected = {matrix.folder(base, c): c for c in cells}
    require(expected and len(expected) == len(cells), "Invalid Preview matrix")
    if a.cache_only:
        ledger = base / "ledger_cache"
        checked = {path.name: read_json(ledger/(path.name+".json")) for path in expected
                   if (ledger/(path.name+".json")).is_file()}
    else:
        audit = read_json(base/"audit.json")
        require(audit["complete_matrix"] and audit["freeze_sha256"] == frozen and
                audit["cells"] == len(matrix.CELLS) and not audit["budget_violations"]
                and not audit["rate_mismatches"], "Run the complete Task 3.7 execution audit first")
        checked = {r["run"]: r for r in audit["runs"]}
        require(len(checked) == audit["cells"], "Duplicate audit rows")
    items = []
    for path, cell in expected.items():
        record = checked.get(path.name)
        if a.cache_only and record is None:
            continue
        require(record is not None and record["run"] == path.name and signature(record, cell._fields) == tuple(cell),
                "Missing or mislabeled verified run")
        items.append((path, matrix.inputs(base, cell)/matrix.SPEC, record))
    require(items, "No audited Preview replays")
    checker = partial(check_one, base=base, frozen=frozen, fresh=a.fresh)
    if a.workers == 1:
        results = list(map(checker, items))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as workers:
            results = list(workers.map(checker, items))
    if not a.cache_only:
        output(base, results, frozen)
    print("Checked", len(results), "uncapped Preview runs", "(cache only)" if a.cache_only else "")


if __name__ == "__main__":
    main()
