"""Recover physical GPU slots from a recorded Crius upgrade pass, without using changed flags."""

from collections import Counter, defaultdict

from task3_0_load import NODES, TYPES


def endpoint(steps, row, previous):
    """Map every running job to its (node, zero-based slot) set, or None if ambiguous.

    After the last upgrade, Arena's redundant-migration cleanup can exchange
    whole nodes within a GPU type, preserving slot indices. Group by final
    tenants and cardinalities. Never guess when possible source rows disagree.
    """
    final = defaultdict(dict)
    result = {}
    for item in row["running"]:
        job = item["job"]
        result[job] = set()
        for node, count, *_ in item["nodes"]:
            final[node][job] = count

    last = next((x for x in reversed(steps) if x["kind"] == "upgrade"), None)
    layouts = defaultdict(set)
    if last is not None:
        table = last["base"].copy()
        if last["selected"] is not None:
            table.update(last["candidates"][last["selected"]]["rows"])
        for node, slots in table.items():
            counts = Counter(j for j in slots if j)
            # Single-tenant full nodes have only one possible final layout.
            if not counts or (len(counts) == 1 and sum(counts.values()) == len(slots)):
                continue
            layouts[NODES[node], frozenset(counts.items())].add(tuple(slots))

    for node, occupants in final.items():
        gpu = NODES[node]
        width = TYPES[gpu][1]
        if sum(occupants.values()) > width:
            raise ValueError(f"Overfilled {node} at round {row['round']}")
        for job, cards in occupants.items():
            if result[job] is None:
                continue
            if cards == width:
                indices = range(width)
            elif last is not None:
                candidates = layouts[gpu, frozenset(occupants.items())]
                masks = {tuple(k for k, owner in enumerate(slots) if owner == job) for slots in candidates}
                indices = next(iter(masks)) if len(masks) == 1 else ()
            elif not steps:
                # A tick without a search event retains the previous assignment.
                indices = [k for n, k in previous.get(job) or () if n == node]
            else:
                indices = ()
            if len(indices) == cards:
                result[job].update((node, k) for k in indices)
            else:
                result[job] = None
    return {j: frozenset(v) if v is not None else None for j, v in result.items()}


def changes(current, previous):
    """Arena bills a job when it gains at least one slot, including an initial allocation."""
    return {job: None if slots is None or (job in previous and previous[job] is None)
            else bool(slots - previous.get(job, frozenset())) for job, slots in current.items()}
