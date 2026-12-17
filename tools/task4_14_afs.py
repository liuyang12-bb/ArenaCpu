"""AFS-L-adapt for the Task 4.14 replay. Run this file for small deterministic tests.

Reference: Hwang et al., Elastic Resource Sharing for Distributed Deep Learning,
NSDI 2021, §3.2 Eq. (3), §3.3 Algorithm 1.
https://www.usenix.org/system/files/nsdi21-hwang.pdf#page=6

AFS-L uses known remaining work, awards a first GPU in increasing order of
single-GPU duration, then compares the efficiency of extra GPUs. Its original
resource unit is one interchangeable GPU. Here the admissible configurations
are discrete, type-specific Arena profiles. Only the priority rule is ported.
Execution, topology, reconfiguration charges and event timing belong to the
calling simulator. Neither AP choices nor CPU responses enter this policy.
"""
from math import isfinite


def _winner(a, b):
    """Compare (remaining seconds, job, next width, gain/old, gain/new).

    Eq. (3) gives the longer job b the extra GPU only if its increment
    relative to *new* throughput beats a's increment relative to *old*
    throughput. Both gains here are per extra GPU in the profile jump.
    """
    if a[:2] > b[:2]:
        a, b = b, a
    return b if b[4] > a[3] else a


def _profiles(table, capacities):
    pools = {}
    for (gpu, width), speed in table.items():
        if gpu not in capacities or width > capacities[gpu]:
            continue
        if width < 1 or not isfinite(speed) or speed <= 0:
            raise ValueError("Invalid AFS-L configuration")
        pools.setdefault(gpu, []).append((width, speed))
    # Prune larger configurations dominated by a smaller one. A faster
    # larger configuration beyond a plateau is still an eligible jump.
    for gpu, entries in pools.items():
        curve = []
        for n, p in sorted(entries):
            if not curve or p > curve[-1][1]:
                curve.append((n, p))
        pools[gpu] = curve
    return pools


def allocate(ready, rates, capacities, prev):
    """Recompute {job: (GPU type, count)} on arrival/completion events.

    Absent jobs receive zero GPUs and can resume at the next event. AFS-L
    can change a job's share beyond its request. Use only supplied feasible
    profiles, preserving the caller's exact-only filter when applicable.
    """
    free = dict(capacities)
    plans, work, order = {}, {}, []
    for row in ready:
        job, mk = row["job"], row["model_key"]
        samples = row["remaining_iterations"] * row["batch"]
        if job in work or not isfinite(samples) or samples <= 0:
            raise ValueError("Expected distinct jobs with positive remaining work")
        work[job] = samples
        if mk not in plans:
            curves = _profiles(rates[mk], capacities)
            # Favor a single GPU where possible. For a type without one,
            # the smallest supported gang is the indivisible first grant.
            choices = sorted((curve[0][0], -curve[0][1], gpu)
                             for gpu, curve in curves.items())
            if not choices:
                raise ValueError(f"No AFS-L profile fits the cluster for {mk}")
            plans[mk] = curves, choices
        _, choices = plans[mk]
        duration = samples / -choices[0][1]
        order.append((duration, row["arrive_round"], job, mk))

    # Stage 1. Reuse a selected job's prior GPU type if it fits, even when
    # another pool could run that job faster. This limits migration churn
    # without reserving space for long-running incumbents ahead of short jobs.
    assigned = {gpu: {} for gpu in free}
    for _, _, job, mk in sorted(order):
        curves, choices = plans[mk]
        gpu = prev[job][0] if job in prev else None
        if gpu not in curves or curves[gpu][0][0] > free[gpu]:
            gpu = next((g for n, _, g in choices if n <= free[g]), None)
        if gpu is None:
            continue
        free[gpu] -= curves[gpu][0][0]
        assigned[gpu][job] = (curves[gpu], 0)

    # Stage 2. A job stays within one pool. Linear tournament per grant
    # in deterministic admission order, never a full matrix of job pairs.
    result = {}
    for gpu, members in assigned.items():
        while free[gpu]:
            winner = None
            for job, (curve, idx) in members.items():
                if idx + 1 == len(curve):
                    continue
                n, p = curve[idx]
                m, q = curve[idx + 1]
                if m - n > free[gpu]:
                    continue
                gain = (q - p) / (m - n)
                offer = (work[job] / p, job, m, gain / p, gain / q)
                winner = offer if winner is None else _winner(winner, offer)
            if winner is None:
                break
            _, job, m, _, _ = winner
            curve, idx = members[job]
            free[gpu] -= m - curve[idx][0]
            members[job] = (curve, idx + 1)
        for job, (curve, idx) in members.items():
            result[job] = (gpu, curve[idx][0])
    return result


def _self_test():
    def row(job, work, model="s"):
        return dict(job=job, model_key=model, remaining_iterations=work,
                    batch=1, arrive_round=0)

    short, long = row("s", 20), row("l", 100, "l")
    jobs = [short, long]
    rates = {"s": {("a", 1): 10, ("a", 2): 12},
             "l": {("a", 1): 10, ("a", 2): 20}}
    # AFS-L's one-card stage can preempt a longer incumbent.
    assert allocate([], rates, {"a": 1}, {}) == {}
    assert allocate(jobs, rates, {"a": 1}, {"l": ("a", 1)}) == {"s": ("a", 1)}
    # Eq. (3): 10/20 > 2/10, longer job wins the last GPU.
    expected = {"s": ("a", 1), "l": ("a", 2)}
    assert allocate(jobs, rates, {"a": 3}, {}) == expected
    assert allocate(jobs[::-1], rates, {"a": 3}, {}) == expected
    # Strict inequality: 10/20 == 5/10 favors the shorter job.
    rates["s"]["a", 2] = 15
    assert allocate(jobs, rates, {"a": 3}, {}) == {"s": ("a", 2), "l": ("a", 1)}
    # Both denominator choices matter: 10/20 < 6/10, but 10/10 > 6/10.
    rates["s"]["a", 2] = 16
    assert allocate(jobs, rates, {"a": 3}, {})["s"] == ("a", 2)
    # A four-card-only profile cannot use a spare pair from another pool.
    sparse = {"s": {("a", 4): 10, ("b", 1): 8, ("b", 2): 7, ("b", 4): 16}}
    assert allocate([short], sparse, {"a": 4, "b": 3}, {}) == {"s": ("b", 1)}
    assert allocate([short], sparse, {"a": 4, "b": 4}, {}) == {"s": ("b", 4)}
    assert allocate([short], sparse, {"a": 4, "b": 4}, {"s": ("a", 4)}) == {"s": ("a", 4)}
    # A 2-GPU increment gains 0.5/2 per card, below 0.3 for the short job.
    rates["s"]["a", 2] = 13
    rates["l"] = {("a", 2): 10, ("a", 4): 20}
    assert allocate(jobs, rates, {"a": 5}, {}) == {"s": ("a", 2), "l": ("a", 2)}
    # Compare samples rather than iterations when batch sizes differ.
    assert allocate([dict(short, batch=8), long], rates, {"a": 2}, {}) == {"l": ("a", 2)}


if __name__ == "__main__":
    _self_test()
    print("AFS-L-adapt self-tests passed")
