"""Task 4.4B. Fix selected host quotas to the current per-card share.

The scheduler's candidate previews and actual node contracts both use
ActiveHosts.planner. Leave the response grid, terminal throughput cap, LP,
GPU decisions and distributed-job fallback untouched.
"""
from contextlib import ExitStack
from functools import partial
from math import log
from unittest.mock import patch

import task3_2_allocate as allocation
from task3_2_allocate import EPS, FLOOR, Planner

MODES = ("no_cpu", "no_cache", "no_host")


class FixedAxes(Planner):
    """Keep the original DP, speed floor and equal-sharing outside option."""

    def __init__(self, catalog, cpu, ram, move_ram, *, mode):
        if mode not in MODES or not move_ram:
            raise ValueError("Expected a Task 4.4 host ablation of the joint planner")
        super().__init__(catalog, cpu, ram, move_ram=mode == "no_cpu")
        self.mode = mode

    def options(self, spec, reference):
        if self.mode == "no_cache":
            # Original CPU-only optimizer. The cache quota is continuous.
            return super().options(spec, reference)
        if self.mode == "no_host":
            return [(reference[0], reference[1], 0.)]

        # CPU is fixed at the exact per-card share, including fractional cores
        # on partially occupied nodes. Only the cache dimension is searched.
        cpu = reference[0]
        base = self.rate(spec, *reference)
        result = []
        best = 0.
        for size in self.memory:
            ram = size * spec[0]
            speed = self.rate(spec, cpu, ram)
            if speed < FLOOR * base - EPS or speed <= best + EPS:
                continue
            result.append((cpu, ram, log(speed / base)))
            best = speed
        return result


def planner(mode, catalog, cpu=6, ram=62.5):
    """Return a standalone contract solver for offline ledger verification."""
    return FixedAxes(catalog, cpu, ram, True, mode=mode)


def install(mode):
    """Apply to this process immediately. Use 'with install(mode)' for restoration."""
    if mode not in MODES:
        raise ValueError(f"Unknown host ablation {mode!r}")
    import task3_9_audit as audit
    factory = partial(FixedAxes, mode=mode)
    stack = ExitStack()
    stack.enter_context(patch.object(allocation, "Planner", factory))
    # The ledger verifier imports its own alias to Planner.
    stack.enter_context(patch.object(audit, "Planner", factory))
    return stack
