"""Sia-MIP adaptation for the Task 4.14 common allocation interface.

Sia, SOSP 2023, §3.4, Eq. (4), https://suhasjs.github.io/files/sia-sosp23.pdf
Fixed batch makes statistical efficiency constant. Use the supplied compact
GPU throughputs in place of online estimation. Use p=+0.5 as in Arena's
baselines/sia_sched.py (the paper uses -0.5 by default). The signed waiting
term is -1.1, following the magnitude and sign convention in
https://github.com/siasosp23/artifacts/blob/main/sia-simulator/simulator_config.py#L39-L45

At each arrival/completion event maximize the sum of discounted normalized
goodput raised to p, minus 1.1 per waiting job. For the next 300 s, predict
min(10*n,40) seconds lost on a start or configuration change, replacing
Sia's historical restart discount. The physical slot ledger charges actual
changes, which can include repacking or waive a pure in-place shrink.
"""
from collections import Counter, defaultdict
from math import isclose, isfinite, sqrt
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


WAIT = 1.1
PERIOD = 300


def allocate(ready, rates, capacities, prev):
    """Return alias -> (GPU type, count). An omitted alias waits or pauses.

    Jobs with the same (model, current configuration) have identical feasible
    choices, objective rows and resource costs. Each integer variable counts
    jobs in one such group on a configuration. Every feasible count vector can
    be expanded into individual assignments, so grouping is exact.
    """
    if not ready:
        return {}
    groups = defaultdict(list)
    seen = set()
    for job in ready:
        name = job["job"]
        if name in seen:
            raise ValueError(f"Duplicate Sia-MIP job {name}")
        seen.add(name)
        old = prev.get(name)
        key = (job["model_key"], tuple(old) if old else ())
        groups[key].append((job["arrive_round"], name))

    normalized = {}
    for model, _ in groups:
        if model in normalized:
            continue
        feasible = []
        for cfg, speed in sorted(rates[model].items()):
            gpu, n = cfg
            if n not in (1, 2, 4, 8, 16) or not isfinite(speed) or speed <= 0:
                raise ValueError(f"Invalid Sia-MIP rate {model} {cfg} {speed}")
            if n <= capacities.get(gpu, 0):
                feasible.append((cfg, speed))
        if not feasible:
            raise ValueError(f"No usable configuration for {model}")
        minimum = min(v for _, v in feasible)
        nmin = min(cfg[1] for cfg, _ in feasible)
        normalized[model] = [(cfg, nmin * v / minimum) for cfg, v in feasible]

    keys = sorted(groups)
    cards = sorted(capacities)
    gpu_row = {g: len(keys) + k for k, g in enumerate(cards)}
    rhs = [len(groups[key]) for key in keys] + [capacities[g] for g in cards]
    rows, data, values, upper, columns = [], [], [], [], []
    for i, key in enumerate(keys):
        model, old = key
        best = {}
        for cfg, value in normalized[model]:
            g, n = cfg
            discount = 1. if cfg == old else 1. - min(10*n, 40)/PERIOD
            # Adding WAIT to each assignment drops only a constant from Eq. 4.
            weight = sqrt(value * discount) + WAIT
            # Sorted by increasing n within GPU type. A strictly better,
            # smaller configuration on this type always dominates this one.
            if weight < best.get(g, 0.):
                continue
            best[g] = weight
            columns.append((i, cfg))
            values.append(weight)
            upper.append(min(rhs[i], capacities[g] // n))
            rows.extend((i, gpu_row[g]))
            data.extend((1., float(n)))
    size = len(columns)
    matrix = csc_matrix((data, rows, np.arange(0, 2*size+1, 2)), shape=(len(rhs), size))
    # HiGHS receives the thread and seed settings via scipy's pass-through.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=RuntimeWarning)
        result = milp(-np.asarray(values), integrality=1, bounds=Bounds(0., upper),
                      constraints=LinearConstraint(matrix, -np.inf, rhs),
                      options={"threads": 1, "random_seed": 0, "mip_rel_gap": 0.})
    if not result.success or result.status != 0 or result.x is None:
        raise RuntimeError(f"Sia-MIP solver failed ({result.status}): {result.message}")
    counts = np.rint(result.x).astype(int)
    if (not np.allclose(counts, result.x, atol=1e-6, rtol=0.)
            or np.any(counts < 0) or np.any(counts > upper)
            or np.any(matrix @ counts > rhs)
            or not isclose(-result.fun, np.dot(counts, values), abs_tol=1e-6, rel_tol=1e-8)):
        raise RuntimeError("Invalid Sia-MIP integer allocation")

    assignments = defaultdict(list)
    for (i, cfg), count in zip(columns, counts):
        assignments[i].extend([cfg] * count)
    out = {}
    for i, key in enumerate(keys):
        # Retain incumbents first. Resolve exchangeable jobs in arrival order.
        choices = sorted(assignments[i], key=lambda c: (c != key[1], c))
        for (_, alias), cfg in zip(sorted(groups[key]), choices):
            out[alias] = cfg
    if not out:
        raise RuntimeError("Sia-MIP produced an empty allocation for a feasible ready queue")
    return out


def selftest():
    """Compare grouped MIP with independent, exhaustive per-job optimization."""
    from itertools import product
    import random
    rng = random.Random(414)
    capacities = {"a": 3, "b": 2}
    rates = {"vision": {("a", 1): 5, ("a", 2): 12, ("b", 1): 8, ("b", 2): 15},
             "text": {("a", 2): 16, ("b", 2): 24}}
    ready = [dict(job=f"j{i}", model_key=m, arrive_round=i//2)
             for i, m in enumerate(("vision", "text", "vision", "vision", "text"))]
    for _ in range(10):
        prev = {}
        for j in ready:
            if rng.randrange(2):
                prev[j["job"]] = rng.choice(list(rates[j["model_key"]]))

        def utility(choices):
            used = Counter()
            total = 0.
            for j, cfg in zip(ready, choices, strict=True):
                if not cfg:
                    total -= 1.1
                    continue
                gpu, n = cfg
                used[gpu] += n
                if used[gpu] > capacities[gpu]:
                    return -np.inf
                seconds = 300 if prev.get(j["job"]) == cfg else 300 - min(10*n, 40)
                row = rates[j["model_key"]]
                total += (row[cfg] * min(c[1] for c in row) / min(row.values()) * seconds/300)**.5
            return total

        opt = max(map(utility, product(*[[None, *rates[j["model_key"]]] for j in ready])))
        a = allocate(ready, rates, capacities, prev)
        assert a == allocate(ready[::-1], rates, capacities, prev)
        assert isclose(utility([a.get(j["job"]) for j in ready]), opt, abs_tol=1e-8)
    assert allocate([], rates, capacities, {}) == {}
    one = {"vision": {("a", 1): 1., ("b", 1): 1.}}
    assert allocate(ready[:1], one, capacities, {"j0": ("b", 1)}) == {"j0": ("b", 1)}
    assert allocate([ready[2], ready[0]], one, {"a": 1}, {}) == {"j0": ("a", 1)}
    print("Sia-MIP passed exhaustive objective, permutation, tie, and capacity checks")


if __name__ == "__main__":
    selftest()
