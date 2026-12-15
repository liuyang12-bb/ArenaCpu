"""Read-only preview of Task 3.2 node contracts on a trial GPU allocation."""
from collections import Counter
from functools import lru_cache
from math import fsum
from time import perf_counter

from task3_2_allocate import Planner


class Unrated(ValueError):
    """The candidate or a required neighbour has no usable GPU rate."""


class Preview:
    def __init__(self, controller, move_ram=True):
        self.c = controller
        self.engine, self.host = controller.engine, controller.host
        if self.host.policy != "share" or self.host.input_map != "cards":
            raise ValueError("Expected the independent shared prediction host")
        self.planner = Planner(self.host.catalog, self.host.cpu, self.host.ram, move_ram)
        self.counts = Counter()
        self.solver_wall_s = self.evaluation_wall_s = 0.
        # Planner.solve's default LRU is global to all planner instances. Keep
        # previews out of the execution cache, including its statistics.
        self._solve = lru_cache(maxsize=16384)(self._solve_once)

    def _solve_once(self, capacity, specs):
        start = perf_counter()
        try:
            return Planner.solve.__wrapped__(self.planner, capacity, specs)
        finally:
            self.solver_wall_s += perf_counter() - start

    def stats(self):
        info = self._solve.cache_info()
        return dict(self.counts, solve_requests=info.hits + info.misses,
                    solves=info.misses, cache_hits=info.hits, cache=info._asdict(),
                    solver_wall_s=self.solver_wall_s, evaluation_wall_s=self.evaluation_wall_s)

    def _rate(self, uid, gpu, layout):
        rec = self.engine.records[uid]
        batch = rec["batch"]
        sec = self.engine.gpu_time(self.c.model[uid], batch, gpu, layout)
        if not 0 < sec < 1e9:
            raise Unrated("Unsupported GPU candidate")
        return batch / sec

    def _node(self, table, nid):
        """The caller has refreshed the CRS. None means use shared contracts."""
        occupants = table.counts[nid]
        if len(occupants) < 2:
            return None
        self.counts["colocated_queries"] += 1
        if any(len(table.locations(j)) != 1 for j in occupants):
            self.counts["distributed_kept"] += 1
            return None
        # ActiveHosts.allocate breaks ties by alias, not by UUID or slot order.
        records = self.engine.records
        ids = sorted(occupants, key=lambda j: records[j]["job"])
        gpu = self.c.types[nid]
        specs = []
        for j in ids:
            rec, width = records[j], occupants[j]
            specs.append((width, rec["template"], rec["k_samples_per_s"] / rec["requested_gpus"],
                          self._rate(j, gpu, (width,))))
        decision = self._solve(self.engine.capacity[nid][0], tuple(specs))
        return dict(zip(ids, decision))

    def node_plan(self, table, nid):
        """All local contracts, keyed by job UUID. No mutations to live quotas."""
        table.refresh()
        result = self._node(table, nid)
        if result is not None:
            return result
        used = sum(table.counts[nid].values())
        capacity = self.engine.capacity[nid][0]
        return {j: self.host.node_share(capacity, used, width)
                for j, width in table.counts[nid].items()}

    def _allocation(self, table, uid, nodes, shared):
        plan = self._node(table, nodes[0]) if not shared and len(nodes) == 1 else None
        alloc = []
        for nid in nodes:
            capacity, alias = self.engine.capacity[nid]
            counts = table.counts[nid]
            width = counts[uid]
            equal = self.host.node_share(capacity, sum(counts.values()), width)
            quota = equal if plan is None else plan[uid]
            if quota != equal:
                self.counts["changed_quota_predictions"] += 1
            alloc.append((alias, width, *quota))
        return alloc

    def allocate(self, table, uid, shared=False):
        """Return [(node alias, GPU count, CPU cores, memory GB), ...]."""
        return self._allocation(table, uid, table.locations(uid), shared)

    def _plan(self, uid, table, nodes, shared):
        gpu = self.c.types[nodes[0]]
        layout = tuple(table.counts[n][uid] for n in nodes)
        if len(set(layout)) != 1 or any(self.c.types[n] != gpu for n in nodes):
            raise ValueError("Unexpected heterogeneous job placement")
        gpu_rate = self._rate(uid, gpu, layout)
        alloc = self._allocation(table, uid, nodes, shared)
        host_rate = self.host.limit(self.engine.records[uid], alloc)
        return gpu, layout, alloc, gpu_rate, host_rate

    def placement(self, uid, table, shared=False):
        """Task 3.4 placement fields with the same trial quotas used for scoring."""
        nodes = table.locations(uid)
        if not nodes:
            raise ValueError("Missing job in candidate table")
        gpu, layout, alloc, gpu_rate, host_rate = self._plan(uid, table, nodes, shared)
        bound = [(alias, width, self.engine.capacity[n][0] * self.host.cpu, ram)
                 for n, (alias, width, _, ram) in zip(nodes, alloc)]
        ceiling = min(gpu_rate, self.host.limit(self.engine.records[uid], bound))
        return dict(gpu=gpu, cards=sum(layout), nodes=alloc, gpu_rate=gpu_rate, host_rate=host_rate,
                    rate=min(gpu_rate, host_rate), cpu_only_ceiling=ceiling,
                    tune_s=self.engine.tune(sum(layout)))

    def progress(self, uid, table, shared=False):
        """Cap progress by remaining work after the original reconfiguration charge."""
        nodes = table.locations(uid)
        if not nodes:
            return 0.
        try:
            gpu, layout, _, gpu_rate, host_rate = self._plan(uid, table, nodes, shared)
        except Unrated:
            return None
        rec = self.engine.records[uid]
        key = f"{len(layout)}_{gpu}_{len(layout)}_n_{layout[0]}_d"
        self.c.counts["predicted_exact" if (rec["model_key"], key) in self.engine.exact
                      else "predicted_native_fallback"] += 1
        moved = any(slot["used_job_id"] == uid and slot != self.c.previous.get(n)[g]
                    for n in nodes for g, slot in table.get(n).items())
        cost = self.engine.tune(sum(layout)) if moved else rec["debt_s"]
        reference = rec["batch"] * rec["input_iter"] / rec["reference_seconds"]
        return min(rec["remaining_iterations"] * rec["batch"],
                   min(gpu_rate, host_rate) * max(0, self.engine.interval - cost)) / reference

    def evaluate(self, uid, base, table, cache):
        """Rerank.evaluate with neighbours on unchanged nodes whose DP eligibility changes."""
        start = perf_counter()
        self.counts["evaluations"] += 1
        try:
            table.refresh()
            base.refresh()
            affected = {uid}
            for n, row in table.items():
                if row != base.get(n):
                    affected.update(base.counts[n])
                    affected.update(table.counts[n])
            # A job spanning A+B can shrink to just A without changing any slot
            # on A. Every co-resident on A then becomes eligible for a quota change.
            before = len(affected)
            for j in tuple(affected):
                old, new = base.locations(j), table.locations(j)
                if len(old) == 1 and len(new) > 1:
                    affected.update(base.counts[old[0]])
                if len(new) == 1 and len(old) > 1:
                    affected.update(table.counts[new[0]])
            self.counts["extra_neighbors"] += len(affected) - before
            delta = {}
            for j in affected:
                if j not in cache:
                    cache[j] = self.progress(j, base)
                if not table.locations(j):
                    raise ValueError("Unexpected eviction in feasible option")
                after = self.progress(j, table)
                if after is None or cache[j] is None:
                    self.c.counts["unrated_candidates"] += 1
                    return None
                delta[j] = after - cache[j]
            return fsum(delta.values()), delta
        finally:
            self.evaluation_wall_s += perf_counter() - start
