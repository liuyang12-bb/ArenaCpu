"""Task 4.16. Match low/high CPU hosts within each GPU type and node width.

Only the physical host budget changes. LP and marginal scores use the original
nominal six-core reference. Physical previews (when H is on) and commits use
the same node-specific CPU quotas and the same beta/6 loading fraction.
"""
from collections import defaultdict

from task3_1_audit import require
from task3_2_allocate import EPS, FLOOR, Planner
from task4_9_model import key
from task4_9_policy import Contracts
from task4_15_policy import Conditional as Prior


def node_cpu(nodes, spread=0, flip=False):
    """Return CPU cores per installed GPU, keyed by stable node alias."""
    require(type(spread) is int and 0 <= spread <= 5 and type(flip) is bool,
            "Expected integral CPU spread in [0,5] and a Boolean flip")
    groups = defaultdict(list)
    for alias, (gpu, width) in nodes.items():
        groups[gpu, width].append(alias)
    mapping = {}
    for aliases in groups.values():
        require(not spread or len(aliases) % 2 == 0, "Incomplete matched host pair")
        for i, alias in enumerate(sorted(aliases)):
            mapping[alias] = 6 + spread if (i % 2) ^ flip else 6 - spread
        require(sum(mapping[n] for n in aliases) == 6*len(aliases), "CPU budget drift")
    return mapping


class _NodeContracts(Contracts):
    """One solver per CPU tier. Different tiers never share cached solutions."""
    def __init__(self, service, cpu):
        self.service = service
        host = service.e.host
        Planner.__init__(self, host.catalog, cpu, host.ram, move_ram=False)

    def share(self, cap, used, width):
        weight = width*cap/used
        return weight*self.cpu, weight*self.ram

    def solve(self, capacity, specs):
        # The 4.15 runner patches Contracts.solve for a homogeneous cluster.
        # Use the same grid DP here, with this node's budget and outside option.
        try:
            return Planner.solve(self, capacity, specs)
        except ValueError as exc:
            if str(exc) != "Equal shares should always have feasible grid points":
                raise
        used = sum(spec[0] for spec in specs)
        equal = tuple(self.share(capacity, used, spec[0]) for spec in specs)
        # With a partially occupied CPU-rich node even the top tabulated CPU
        # point can fail the per-job floor. Distinguish that case from excess
        # aggregate minimum demand. Both imply an empty discrete frontier.
        least = 0
        stats = self.service.stats
        for spec, (cpu, ram) in zip(specs, equal, strict=True):
            threshold = FLOOR*self.rate(spec, cpu, ram)-EPS
            valid = [q*spec[0] for q in self.cores if self.rate(spec, q*spec[0], ram) >= threshold]
            if not valid:
                stats["grid_no_option_calls"] += 1
                stats["grid_no_option_commits"] += int(self.service._committing)
                break
            least += min(valid)
        else:
            excess = least-capacity*self.cpu
            require(excess > EPS, "Discrete solver rejected a feasible CPU allocation")
            stats["grid_min_excess_max"] = max(stats["grid_min_excess_max"], excess)
        stats["grid_empty_calls"] += 1
        stats["grid_empty_commits"] += int(self.service._committing)
        return equal


class Conditional(Prior):
    """Drop-in 4.15 controller with CPU tiers fixed for the entire simulation."""
    def __init__(self, e, rates, pool, bits, *, spread=0, flip=False):
        super().__init__(e, rates, pool, bits)
        require(e.host.cpu == 6 and e.host.ram == 62.5 and e.host.policy == "share",
                "Unexpected nominal host parameters")
        pool_by_id = e.scheduler.resource_interface.node_pool
        topology = {alias:(pool_by_id[n].gpu_type, width)
                    for n,(width,alias) in e.capacity.items()}
        require(len(topology) == len(e.capacity), "Repeated node alias")
        self.cpu_per_gpu = node_cpu(topology, spread, flip)
        self.solvers = {c:_NodeContracts(self, c) for c in set(self.cpu_per_gpu.values())}
        self._committing = False

    def assign(self, shapes, commit):
        require(commit or self.predict_host, "Unexpected CPU-aware preview")
        require(self.legacy is None, "Incompatible legacy contract controller")
        self._committing = commit
        try:
            return self._assign(shapes, commit)
        finally:
            self._committing = False

    def _assign(self, shapes, commit):
        # Same eligibility, AP locks and order as task4_9_policy.Service.assign.
        by_node, alloc, specs = defaultdict(list), defaultdict(list), {}
        for uid, (gpu, where, reset) in shapes.items():
            w = where[0][1]
            dk = key(gpu, len(where), w)
            r = self.e.records[uid]
            if dk not in self.model.rates[r["model_key"]] or any(v != w for _,v in where):
                return None
            specs[uid] = (w, r["template"], r["model_key"], dk, self.lock(uid, dk, reset))
            for n,_ in where:
                by_node[n].append((r["job"], uid, w))
        for n, people in by_node.items():
            cap, alias = self.e.capacity[n]
            solver = self.solvers[self.cpu_per_gpu[alias]]
            used = sum(w for _,_,w in people)
            require(0 < used <= cap, "GPU capacity exceeded")
            people.sort()
            shares = [solver.share(cap, used, w) for _,_,w in people]
            if self.aware and len(people)>1 and all(len(shapes[j][1])==1 for _,j,_ in people):
                quotas = solver.solve(cap, tuple(specs[j] for _,j,_ in people))
                self.stats["commit_knapsacks" if commit else "forecast_knapsacks"] += 1
            else:
                quotas = shares
            cpu = ram = 0.
            for (_,j,w),(c,m),(base_cpu,base_ram) in zip(people, quotas, shares, strict=True):
                require(m == base_ram and c > 0, "Invalid per-node host allocation")
                if commit and abs(c-base_cpu)>1e-8:
                    self.stats["active_node_contracts"] += 1
                cpu += c
                ram += m
                alloc[j].append((alias, w, c, m))
            require(cpu <= cap*solver.cpu+1e-8 and ram <= cap*solver.ram+1e-8,
                    "Node CPU or cache capacity exceeded")
        result = {}
        for uid, (_,t,mk,dk,lock) in specs.items():
            nodes = sorted(alloc[uid])
            choice = self.model.choose(mk, t, dk, tuple(a[1:] for a in nodes), self.optimize, lock)
            result[uid] = (choice, nodes, dk)
        return result
