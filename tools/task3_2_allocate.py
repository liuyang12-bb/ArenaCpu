"""Allocate node-local CPU and cache quotas after Crius commits a GPU placement."""
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from math import log
from time import perf_counter

FLOOR = .80
EPS = 1e-10


class Planner:
    """Multiple-choice knapsack on two resource axes, with equal sharing as the outside option."""

    def __init__(self, catalog, cpu, ram, move_ram):
        self.cpu = cpu
        self.ram = ram
        self.move_ram = move_ram
        self.cores = tuple(catalog["cpu_per_gpu"])
        self.memory = tuple(catalog["ram_gb_per_gpu"])
        self.responses = {k: v["fractions"] for k, v in catalog["templates"].items()}
        if min(self.cores) > cpu or min(self.memory) > ram:
            raise ValueError("Budget below the response table")

    def rate(self, spec, cpu, ram):
        width, template, k, gpu = spec
        i = bisect_right(self.cores, cpu / width + 1e-9) - 1
        j = bisect_right(self.memory, ram / width + 1e-9) - 1
        if i < 0 or j < 0:
            raise ValueError("Unsupported resource assignment")
        return min(gpu, k * width * self.responses[template][i][j])

    def options(self, spec, reference):
        width = spec[0]
        target = self.rate(spec, *reference)
        frontier = []
        # Equal memory remains continuous in the CPU-only arm.
        mem = [m * width for m in self.memory] if self.move_ram else [reference[1]]
        for cores in self.cores:
            for ram in mem:
                cpu = cores * width
                rate = self.rate(spec, cpu, ram)
                if rate < FLOOR * target - EPS:
                    continue
                if any(m <= ram and v >= rate - EPS for _, m, v in frontier):
                    continue
                frontier.append((cpu, ram, rate))
        return [(c, m, log(v / target)) for c, m, v in frontier]

    @lru_cache(maxsize=16384)
    def solve(self, capacity, specs):
        """Each spec is (local GPU count, template, K/requested cards, GPU samples/s)."""
        occupied = sum(s[0] for s in specs)
        if not 0 < occupied <= capacity:
            raise ValueError("Invalid occupancy")
        budget = capacity * self.cpu, capacity * self.ram
        equal = tuple((s[0] * capacity / occupied * self.cpu,
                       s[0] * capacity / occupied * self.ram) for s in specs)
        if len(specs) == 1:
            return equal
        states = {(0, 0.): (0., ())}
        for spec, reference in zip(specs, equal):
            next_states = {}
            for cpu, ram, gain in self.options(spec, reference):
                for (c, m), (value, plan) in states.items():
                    used = c + cpu, m + ram
                    if used[0] > budget[0] + EPS or used[1] > budget[1] + EPS:
                        continue
                    if used not in next_states or value + gain > next_states[used][0] + EPS:
                        next_states[used] = value + gain, plan + ((cpu, ram),)
            states = next_states
        if not states:
            raise ValueError("Equal shares should always have feasible grid points")
        value, best = max(states.values(), key=lambda item: item[0])
        if value <= EPS:
            return equal
        for i in (0, 1):
            if sum(q[i] for q in best) > budget[i] + 1e-8:
                raise ValueError("Overspent host budget")
        return best


class ActiveHosts:
    """Install explicit job/node contracts on each scheduling event, then hold until the next."""
    def __init__(self, engine, move_ram):
        self.engine = engine
        self.host = engine.host
        self.planner = Planner(self.host.catalog, self.host.cpu, self.host.ram, move_ram)
        self.counts = Counter()
        self.wall = 0.
        self.contracts = {}
        self.original = self.host.limit
        self.host.limit = self.limit

    def limit(self, record, allocations):
        # Only actual execution uses this instance. The Host-Rank scorer has a separate
        # shared host object. Write final quotas into the same node tuples the ledger logs.
        quota = self.contracts.get(record["job"])
        if quota is not None:
            node, cards, cpu, ram = quota
            if len(allocations) != 1 or allocations[0][:2] != (node, cards):
                raise ValueError("Stale node quota")
            allocations[0] = quota
        return self.original(record, allocations)

    def allocate(self):
        start = perf_counter()
        self.contracts = {}
        e = self.engine
        jobs = defaultdict(list)
        for job in e.scheduler.running_job_queue:
            mapping = job.resource_alloc.node_to_gpu_table
            for nid, slots in mapping.items():
                jobs[nid].append((job, len(slots), len(mapping)))
        self.counts["plans"] += 1
        for nid, occupants in jobs.items():
            if len(occupants) < 2:
                continue
            self.counts["colocated_node_events"] += 1
            # Preserve the original all-node bottleneck for distributed jobs. No cross-node loans.
            if any(size != 1 for _, _, size in occupants):
                self.counts["distributed_kept"] += 1
                continue
            occupants.sort(key=lambda x: x[0].alias)
            capacity, node = e.capacity[nid]
            specs = []
            for job, width, _ in occupants:
                rec = e.records[job.uuid]
                gpu = job.resource_quota.gpu_type
                seconds = e.gpu_time(job.model_name, job.batch_size, gpu, (width,))
                if not 0 < seconds < 1e9:
                    raise ValueError("Unsupported committed GPU speed")
                specs.append((width, rec["template"], rec["k_samples_per_s"] / rec["requested_gpus"],
                              job.batch_size / seconds))
            plan = self.planner.solve(capacity, tuple(specs))
            used = sum(x[0] for x in specs)
            for (job, width, _), (cpu, ram) in zip(occupants, plan):
                if (cpu, ram) != self.host.node_share(capacity, used, width):
                    self.contracts[job.alias] = (node, width, cpu, ram)
                    self.counts["changed_contracts"] += 1
        self.wall += perf_counter() - start

    def stats(self):
        return dict(self.counts, allocation_wall_s=self.wall,
                    cache=self.planner.solve.cache_info()._asdict())
