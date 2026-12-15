"""Task 4.4B. One diagnostic switch per isolated Priority replay process."""
from contextlib import ExitStack
from functools import wraps
from math import fsum
from unittest.mock import patch

from task4_0_score import progress


MODES = ("no_preview", "no_cross", "no_transfer")


def nominal_layout(bridge, table, removed=()):
    """Use nominal supply per occupied card, ignoring prospective node sharing.

    Preserve the profile lookup, balanced-locality check, slot charges and job
    exclusions in task4_0_score.preview and task4_2_score.layout. The actual
    execution path still computes both quotas and enforces physical limits.
    """
    table.refresh()
    result = {}
    for uid, nodes in table.positions.items():
        if uid in removed or uid not in bridge.values:
            continue
        widths = [table.counts[n][uid] for n in nodes]
        gpu = bridge.ri.node_pool[nodes[0]].gpu_type
        k = len(nodes)
        model = bridge.e.records[uid]["model_key"]
        evidence = bridge.rates[model].get(f"{k}_{gpu}_{k}_n_{widths[0]}_d")
        if not evidence or min(widths) != max(widths):
            return None
        top, left, _, per_card = bridge.values[uid]
        count = sum(widths)
        speed = min(evidence[0], per_card * count)
        changed = any(bridge.prior_slots[n][gid] != uid for n in nodes
                      for gid, slot in table.get(n).items() if slot["used_job_id"] == uid)
        result[uid] = (left, top, speed, bridge.e.tune(count) if changed else 0)
    return result


def nominal_preview(bridge, table, removed):
    bridge.stats["nominal_previews"] += 1
    layout = nominal_layout(bridge, table, removed)
    if layout is None:
        return None
    return fsum(progress(*row) for row in layout.values())


def pair_layout(bridge, table):
    bridge.stats["nominal_layouts"] += 1
    return nominal_layout(bridge, table)


def install(mode):
    """Install before Priority.install(). Return a stack for optional restoration.

    no_cross disables Arena's own HTC search and cross-model pairs after the
    initial hardware choice. no_transfer suppresses the added two-job actions
    only. Native upgrades, shrinking, migration limits and fees remain in force.
    """
    if mode not in MODES:
        raise ValueError(f"Unexpected GPU ablation: {mode}")
    import task4_0_policy as fit
    import task4_2_exchange as exchange
    from task4_2_policy import Adaptive

    original = Adaptive.install
    if hasattr(original, "_gpu_ablation"):
        raise RuntimeError("Use one GPU ablation per process")

    @wraps(original)
    def configure(self):
        if self.arm != "balance" or self.s.disable_htc:
            raise ValueError("Expected unmodified Balance parent")
        self.stats["ablate_" + mode] += 1
        if mode == "no_cross":
            # Both the native fit/upgrade paths and Matching consult this flag.
            self.s.disable_htc = True
        elif mode == "no_transfer":
            def empty_shortlist():
                self.exchange.ready = True
                self.exchange.candidate = None
            self.exchange.shortlist = empty_shortlist
        return original(self)

    configure._gpu_ablation = mode
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(Adaptive, "install", configure))
        if mode == "no_preview":
            # Replace both bound call sites, including the before/after pair test.
            hooks.enter_context(patch.object(fit, "preview", nominal_preview))
            hooks.enter_context(patch.object(exchange, "layout", pair_layout))
        return hooks.pop_all()
