"""Task 4.4B diagnostic. Enumerate host supply ceilings on the frozen grid.

One row per node capacity, occupied card count and response template. A
single-card focal job gives the largest budget per card for each resource.
No simulator replays or policy-selection results enter these calculations.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_audit import require
from task3_3_load import write_csv
import task4_4_matrix as matrix


def inputs(base=matrix.BASE):
    frozen = read_json(base / "freeze.json")
    catalog = read_json(CATALOG)
    require(digest(CATALOG) == frozen["oracle"]["catalog_sha256"], "Catalog drift")
    require(digest(Path(__file__).with_name("task2_9_simulate.py")) ==
            frozen["modules"]["task2_9_simulate"], "Host lookup drift")
    budgets, specs, families = set(), set(), set()
    for cell in matrix.cells(dict(seeds=frozen["seeds"], policies=["share"])):
        source, out = matrix.source(base, cell), matrix.folder(base, cell)
        pins = frozen["inputs"][source.name]
        spec = source / matrix.hold.SPEC
        require(digest(spec) == pins["topology_sha256"], "Topology drift")
        require(digest(source / "labels.json") == pins["labels_sha256"], "Template drift")
        require(digest(out / "run.json") == frozen["controls"][out.name]["run.json"], "Budget drift")
        run = read_json(out / "run.json")
        budgets.add((run["cpu"], run["ram"]))
        specs.add(pins["topology_sha256"])
        families.add(tuple(sorted(set(read_json(source / "labels.json").values()))))
    (cpu, ram), = budgets
    topology_hash, = specs
    templates, = families
    require(set(templates) == set(catalog["templates"]), "Different profile set")
    capacities = Counter(topology(spec).values())
    require(sum(capacities.values()) == 42 and
            sum(count * width for (_, width), count in capacities.items()) == 128, "Unexpected cluster")
    return HostModel(catalog, "share", cpu, ram, "cards"), templates, capacities, topology_hash


def ceilings(host, template, capacity, occupied):
    cpu_grid = host.catalog["cpu_per_gpu"]
    ram_grid = host.catalog["ram_gb_per_gpu"]
    c0, m0 = host.node_share(capacity, occupied, 1)
    cmax = capacity * host.cpu - (occupied - 1) * min(cpu_grid)
    mmax = capacity * host.ram - (occupied - 1) * min(ram_grid)
    # Start at the exact continuous share. Only the movable axes may increase.
    cs = [c0] + [x for x in cpu_grid if c0 < x <= cmax]
    ms = [m0] + [x for x in ram_grid if m0 < x <= mmax]
    values = {(c, m): host.fraction(template, c, m) for c, m in product(cs, ms)}
    base = values[c0, m0]
    cache = max(values[c0, m] for m in ms)
    cpu = max(values[c, m0] for c in cs)
    joint = max(values.values())
    require(0 < base <= min(cache, cpu) <= max(cache, cpu) <= joint <= 1, "Invalid response")
    return dict(capacity=capacity, occupied=occupied, template=template,
                cpu_share_per_card=c0, cache_share_gb_per_card=m0,
                cpu_bound_per_card=cmax, cache_bound_gb_per_card=mmax,
                shared_fraction=base, cache_only_fraction=cache, cpu_only_fraction=cpu,
                joint_fraction=joint, cache_only_gain_pct=100 * (cache / base - 1),
                cpu_only_gain_pct=100 * (cpu / base - 1), joint_gain_pct=100 * (joint / base - 1),
                joint_over_cpu_pct=100 * (joint / cpu - 1))


def counts(rows):
    result = dict(states=len(rows))
    for key in ("cache_only_gain_pct", "cpu_only_gain_pct", "joint_gain_pct", "joint_over_cpu_pct"):
        result[key] = dict(positive_states=sum(r[key] > 1e-9 for r in rows),
                           max_pct=max(r[key] for r in rows))
    return result


def main(base=matrix.BASE):
    host, templates, nodes, topology_hash = inputs(base)
    capacities = sorted({n for _, n in nodes})
    rows = [ceilings(host, t, n, u) for n in capacities for u in range(1, n + 1) for t in templates]
    shared = [r for r in rows if r["occupied"] >= 2]
    require(all(r["joint_gain_pct"] == 0 for r in rows if r["occupied"] == 1), "Solo job gain")
    # Verify the budget-independent statement too. Holding CPU fixed, even
    # granting the top cache column cannot rescue a saturated profile.
    unrestricted = sum(host.fraction(r["template"], r["cpu_share_per_card"],
                                     max(host.catalog["ram_gb_per_gpu"])) > r["shared_fraction"] + 1e-12
                       for r in rows)
    sensitive = {}
    for name in templates:
        table = host.catalog["templates"][name]["fractions"]
        sensitive[name] = [c for c, line in zip(host.catalog["cpu_per_gpu"], table, strict=True)
                           if max(line) > min(line)]
    csv = base / "response.csv"
    write_csv(csv, rows)
    summary = dict(
        description="Task 4.4B static upper bounds on per-card data supply before GPU clipping",
        assumptions=[
            "Count each (node capacity, occupied cards, template) once, including one solo state per capacity and template. No trace-frequency weighting.",
            "At occupancy u, the per-card equal share is capacity/u times the resource budget per card.",
            "For w focal cards, per-card upper bound = peer_min + (node_budget - u * peer_min) / w. The largest value occurs at w=1.",
            "Reserve only the grid minimum for each other occupied card. Ignore peer speed floors, GPU ceilings, distributed layouts, queueing and migration.",
            "Enumerate non-decreasing quotas from the equal share and compare response fractions. Percentages are relative to the shared fraction except joint_over_cpu_pct.",
            "Supply ceilings are not observed speedups, scheduler decisions, trace frequencies, or JCT reductions."
        ],
        cpu_per_card=host.cpu, cache_gb_per_card=host.ram,
        peer_min_cpu_per_card=min(host.catalog["cpu_per_gpu"]),
        peer_min_cache_gb_per_card=min(host.catalog["ram_gb_per_gpu"]),
        node_counts={gpu: dict(cards=n, nodes=count) for (gpu, n), count in sorted(nodes.items())},
        cpu_rows_sensitive_to_cache=sensitive,
        all_states=counts(rows), potential_colocation=counts(shared),
        potential_colocation_by_template={t: counts([r for r in shared if r["template"] == t])
                                          for t in templates},
        unrestricted_top_cache_improvements=unrestricted,
        freeze_sha256=digest(base / "freeze.json"), catalog_sha256=digest(CATALOG),
        topology_sha256=topology_hash, script_sha256=digest(Path(__file__)), csv_sha256=digest(csv))
    write_json(base / "response.json", summary)
    print("Host response bounds", summary["potential_colocation"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=matrix.BASE)
    main(p.parse_args().base.resolve())
