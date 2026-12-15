"""Task 3.8 diagnostic planner. No future arrivals, service from finished jobs or replay traces."""
from collections import defaultdict, Counter
from math import log1p, sqrt
from typing import NamedTuple
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csc_matrix

WIDTHS = (1, 2, 4, 8, 16)


class Offer(NamedTuple):
    gpu: str
    cards: int
    cpu: int
    mem: int  # cache in 62.5 GB units per card
    speed: float


def device(gpu, cards, capacity):
    local = min(cards, capacity)
    nodes, extra = divmod(cards, local)
    if extra:
        raise ValueError("Uneven GPU layout")
    return f"{nodes}_{gpu}_{nodes}_n_{local}_d"


class Planner:
    """Solve an aggregate relaxation, pack integral contracts and improve spare CPU/cache locally."""

    def __init__(self, nodes, rates, catalog, cpu, policy):
        self.nodes, self.rates, self.cpu, self.policy = nodes, rates, cpu, policy
        self.capacity = dict(nodes.values())
        self.by_type = defaultdict(list)
        for node, (gpu, _) in nodes.items():
            self.by_type[gpu].append(node)
        self.cards = {k: len(row)*self.capacity[k] for k, row in self.by_type.items()}
        self.total = sum(self.cards.values())
        self.move_cpu = policy not in ("gpu", "shared")
        self.move_ram = self.move_cpu and policy != "fixed_ram"
        self.catalog = catalog
        if catalog["ram_gb_per_gpu"][:2] != [62.5, 125]:
            raise ValueError("Unexpected cache grid")
        self.demand = {}
        self.stats = Counter()

    def choices(self, job):
        mk, t = job["model_key"], job["template"]
        kind = job["reference_device_key"].split("_")[1]
        width, k = job["requested_gpus"], job["k_samples_per_s"]
        key = (mk, t, kind, width, k)
        if key in self.demand:
            return self.demand[key]
        curves = self.catalog["templates"][t]["fractions"]
        cores = self.catalog["cpu_per_gpu"]
        # The two highest cache columns must have no extra effect in this table.
        if any(any(x != values[1] for x in values[2:]) for values in curves):
            raise ValueError("Cache response changed")
        options = []
        for gpu, cap in self.capacity.items():
            if self.policy == "fixed_type" and gpu != kind:
                continue
            for n in WIDTHS:
                if n > self.cards[gpu] or self.policy == "fixed_width" and n != width:
                    continue
                lookup = self.rates[mk].get(device(gpu, n, cap))
                if not lookup:
                    continue
                rate = lookup[0]
                if not self.move_cpu:
                    if self.policy == "shared":
                        rate = min(rate, k*n/width*curves[cores.index(self.cpu)][0])
                    options.append(Offer(gpu, n, self.cpu, 1, rate))
                    continue
                # Every retained option can fit on an empty node (or several full nodes).
                frontier = []
                for i, c in enumerate(cores):
                    if c * min(n, cap) > cap * self.cpu:
                        break
                    for m in ((1, 2) if self.move_ram and n*2 <= cap else (1,)):
                        speed = min(rate, k*n/width*curves[i][m-1])
                        if any(o.mem <= m and o.speed >= speed-1e-10 for o in frontier):
                            continue
                        frontier.append(Offer(gpu, n, c, m, speed))
                options.extend(frontier)
        if not options:
            raise ValueError("No GPU configuration")
        top = max(self.rates[mk][d][0] for g in self.capacity
                  if (d := device(g, 1, self.capacity[g])) in self.rates[mk])
        self.demand[key] = options, top
        return options, top

    def relax(self, active, previous, step):
        # Sparse columns have one job constraint and three family budget constraints.
        keys = list(active)
        nr = len(keys)
        cap = np.ones(nr+3*len(self.cards))
        where = {}
        for i, (g, n) in enumerate(self.cards.items()):
            b = where[g] = nr+3*i
            cap[b:b+3] = n, n*self.cpu, n
        rows, coefficients, scores, offers = [], [], [], []
        spans, weights = {}, {}
        for i, j in enumerate(keys):
            a = active[j]
            options, top = self.choices(a)
            remaining = a["remaining_iterations"] * a["batch"]
            age = step-a["arrive_round"]
            weight = 1. if self.policy == "uniform" else (
                sqrt(25/max(1., remaining/(300*top))) * (1 + min(age, 100)/100))
            weights[j] = weight
            old = previous.get(j, ())
            start = len(offers)
            for offer in options:
                gpu, n, c, m, speed = offer
                delay = 0 if old and old[:2] == (gpu, n) else min(10*n, 40)
                work = min(remaining, speed*(300-delay))
                value = weight * log1p(work / (300*top))
                # Constant admission value discourages buying expansion with queue time.
                scores.append(4. + value)
                offers.append(offer)
                b = where[gpu]
                rows.extend((i, b, b+1, b+2))
                coefficients.extend((1, n, c*n, m*n))
            spans[j] = start, len(offers)
        mat = csc_matrix((np.asarray(coefficients, dtype=float), np.asarray(rows, dtype=np.int32),
                          np.arange(0, 4*len(offers)+1, 4, dtype=np.int32)),
                         shape=(len(cap), len(offers)))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
            result = linprog(-np.asarray(scores), A_ub=mat, b_ub=cap, method="highs-ds",
                             options={"threads": 1, "random_seed": 0})
        if not result.success:
            raise ArithmeticError(result.message)
        self.stats["solves"] += 1
        self.stats["configurations"] += len(offers)
        x = result.x
        ranks = {}
        for j, (a, b) in spans.items():
            order = sorted(range(a, b), key=lambda h: (x[h], scores[h], -offers[h].cards), reverse=True)
            if 1e-7 < x[order[0]] < 1-1e-7:
                self.stats["fractional_jobs"] += 1
            ranks[j] = x[order[0]], [offers[h] for h in order]
        return ranks, weights

    def pack(self, ranks, weights, previous):
        # Each residual is (GPU slots, CPU cores, cache units). Do not borrow across nodes.
        left = {n: [cap, cap*self.cpu, cap] for n, (g, cap) in self.nodes.items()}
        selected = {}
        free = self.total
        def priority(j):
            x, options = ranks[j]
            o = options[0]
            return (x > 1e-7, o.cards if x > 1e-7 else 0, x > .999999,
                    o.mem, o.cpu, weights[j])
        order = sorted(ranks, key=priority, reverse=True)
        for i, j in enumerate(order):
            if free == 0:
                break
            # Reserve at least a single GPU for each subsequent arrival if possible.
            limit = free if self.policy == "fixed_width" else max(1, free-(len(order)-i-1))
            old = previous.get(j)
            chosen = None
            for idx, o in enumerate(ranks[j][1]):
                gpu, n, c, m, _ = o
                if n > limit or n > free:
                    continue
                local = min(self.capacity[gpu], n)
                size = n//local
                same = old[2] if old and old[:2] == (gpu, n) else ()
                candidates = [a for a in self.by_type[gpu]
                              if left[a][0] >= local and left[a][1] >= local*c + (left[a][0]-local if free <= len(order)-i else 0)
                              and left[a][2] >= local*m]
                if len(candidates) < size:
                    continue
                candidates.sort(key=lambda a: (a not in same, left[a][0], left[a][1], left[a][2]))
                dest = tuple(sorted(candidates[:size]))
                for a in dest:
                    left[a][0] -= local
                    left[a][1] -= local*c
                    left[a][2] -= local*m
                free -= n
                chosen = o, dest
                self.stats["nonfirst_picks"] += int(idx != 0)
                break
            if chosen:
                selected[j] = chosen
        return selected, left

    def plan(self, active, previous, step):
        """Return {alias: (type, count, node tuple, cores per card, cache GB per card)}."""
        if not active:
            return {}
        ranks, weights = self.relax(active, previous, step)
        selected, left = self.pack(ranks, weights, previous)
        if not selected:
            raise ArithmeticError("No job admitted")
        result = {}
        for j in sorted(selected, key=weights.get, reverse=True):
            offer, dest = selected[j]
            gpu, n, cpu, mem, speed = offer
            cap = self.capacity[gpu]
            local = min(cap, n)
            used = cap - left[dest[0]][0]
            if self.move_cpu:
                # Spend spare resources on the same layout. A job spanning whole
                # nodes has the same resource ceilings on every participating node.
                spare = left[dest[0]]
                feasible = [v for v in ranks[j][1] if v.gpu == gpu and v.cards == n
                            and (v.cpu-cpu)*local <= spare[1] and (v.mem-mem)*local <= spare[2]]
                best = max(feasible, key=lambda v: (v.speed, -v.mem, -v.cpu))
                for node in dest:
                    left[node][1] -= (best.cpu-cpu)*local
                    left[node][2] -= (best.mem-mem)*local
                cpu, mem = best.cpu, best.mem
            else:
                cpu = cap*self.cpu/used
            if not self.move_ram:
                mem = cap/used
            result[j] = gpu, n, dest, cpu, mem*62.5
        return result
