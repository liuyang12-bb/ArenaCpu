"""Task 3.8 offline LP upper bounds on one-round service in frozen Task 3.7 Preview states."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import gzip
from math import fsum, isclose
import os
from pathlib import Path
import re
from time import perf_counter
from typing import NamedTuple
import warnings

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
import scipy
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import load_run, signature
from task3_1_audit import require
from task3_3_audit import ORACLE, POWERS
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_7_headroom import charge, job_state
import task3_7_matrix as matrix

OUT = ROOT / "results/task3_8"
CASES = ((90, 3, 6), (30, 3, 6), (90, 3, 3), (90, 6, 6))
GROUP = ("mix", "load", "cpu")
SCOPES = ("all", "submission", "drain")
MODES = ("anchor", "same_type", "fixed", "fixed_safe", "compact", "compact_safe",
         "elastic", "elastic_safe", "elastic_extra", "direct_targets")
PARENTS = (("anchor", "same_type"), ("anchor", "fixed"), ("anchor", "compact"),
           ("fixed_safe", "fixed"), ("compact_safe", "compact"),
           ("fixed_safe", "elastic_safe"), ("compact_safe", "elastic_safe"),
           *((mode, "elastic") for mode in MODES if mode != "elastic"))
EPS = 1e-7


class Layout(NamedTuple):
    key: str
    kind: int  # index into the ordered per-type capacities
    nodes: int
    width: int
    cards: int
    rate: float
    compact: bool
    direct: bool


def inventory(nodes, rates, models):
    widths = dict(nodes.values())
    counts = Counter(gpu for gpu, _ in nodes.values())
    require(all(w == widths[g] for g, w in nodes.values()), "Inconsistent node widths")
    types = list(widths)
    slots = {g: counts[g]*widths[g] for g in types}
    layouts = {}
    for model in sorted(models):
        options = layouts[model] = {}
        for key, (value, direct) in sorted(rates[model].items()):
            m = re.fullmatch(r"(\d+)_(\w+)_\1_n_(\d+)_d", key)
            require(m is not None and 0 < value < float("inf"), "Invalid GPU oracle key or rate")
            n, gpu, width = int(m[1]), m[2], int(m[3])
            cards = n*width
            require(cards in POWERS and width in POWERS, "Unexpected GPU scale")
            if gpu not in counts or n > counts[gpu] or width > widths[gpu]:
                continue
            options[key] = Layout(key, types.index(gpu), n, width, cards, value,
                                  width == min(cards, widths[gpu]), direct)
        require(options, "No GPU layout fits the recorded cluster")
    return widths, slots, layouts


class Columns(NamedTuple):
    start: np.ndarray    # resource price offset of GPU family, 3 columns per type
    demand: np.ndarray   # total GPU count, cores, cache in units of 62.5 GB
    paid: np.ndarray     # progress before remaining-work cap, single charge
    extra: np.ndarray    # charge in addition to the recorded reconfiguration
    stay: np.ndarray
    same_type: np.ndarray
    fixed: np.ndarray
    compact: np.ndarray
    direct: np.ndarray


class Relaxation:
    """Pool capacities by type. Retain every active job and all rate-table layouts.

    An integer placement maps into these columns even with uneven host quotas on
    multiple nodes. Split the unit assignment according to the job's local card
    shares. Rounding each local quota down to its table point never increases cost.
    Every resulting column's modeled progress is at least the job's bottleneck
    progress, including after clipping to the remaining work. Hence requiring
    individual columns to preserve observed progress also bounds no-harm actions.
    """
    def __init__(self, nodes, rates, models, catalog, cpu, ram):
        widths, slots, self.layouts = inventory(nodes, rates, models)
        self.widths = list(widths.values())
        self.cpu = cpu
        self.types = list(widths)
        self.budget = np.asarray([(s, s*cpu, s) for s in slots.values()], dtype=float).ravel()
        self.catalog = catalog
        require(ram == 62.5 and catalog["ram_gb_per_gpu"][:2] == [62.5, 125],
                "Unexpected cache grid")
        for template in catalog["templates"].values():
            vals = np.asarray(template["fractions"])
            require(np.all(vals[:, 1:] == vals[:, 1:2]) and np.all(np.diff(vals, axis=0) >= 0) and
                    np.all(vals[:, 1] >= vals[:, 0]), "Unexpected lookup plateau")
        self.build = lru_cache(maxsize=8192)(self.columns)

    def columns(self, model, key, seconds, template, k, ref):
        layouts = self.layouts[model]
        old = layouts[key]
        table = self.catalog["templates"][template]["fractions"]
        entries = []
        for layout in layouts.values():
            stayed = layout.key == key
            # A replacement in the final decision pays for the chosen width once.
            # The separate extra-cost arm treats the movement as a second step.
            debit = 0 if stayed else charge(layout.cards)
            elapsed = seconds if stayed else 300-debit
            width, capacity = layout.width, self.widths[layout.kind]
            previous = [0., 0.]
            for i, cores in enumerate(self.catalog["cpu_per_gpu"]):
                if cores*width > self.cpu*capacity:
                    continue
                for m in (0, 1):
                    if width*(1+m) > capacity:
                        continue
                    rate = min(layout.rate, k*layout.cards*table[i][m])
                    # Remove only same-layout resource points with identical or
                    # lower rate and greater consumption of one resource.
                    if rate <= previous[m] or (m and rate <= previous[0]):
                        continue
                    previous[m] = rate
                    entries.append((3*layout.kind, (layout.cards, layout.cards*cores, layout.cards*(1+m)),
                                    elapsed*rate/ref, (seconds-debit)*rate/ref, stayed,
                                    layout.kind == old.kind, layout.cards == old.cards,
                                    stayed or layout.compact, stayed or layout.direct))
        require(entries, "Empty configuration grid")
        return Columns(*(np.asarray(x) for x in zip(*entries)))

    def candidates(self, item, record):
        job = job_state(item, record)
        n = len(item["nodes"])
        width = item["nodes"][0][1]
        require(all(w == width for _, w, *_ in item["nodes"]), "Unexpected placement")
        key = f"{n}_{job.gpu}_{n}_n_{width}_d"
        old = self.layouts[record["model_key"]][key]
        require(isclose(old.rate, job.spec[3], rel_tol=1e-10) and
                old.direct == (item["evidence"] == "exact"), "Recorded GPU layout disagrees with oracle")
        col = self.build(record["model_key"], key, job.time, job.spec[1], job.spec[2], job.ref)
        cap = job.work/job.ref
        return job.base, col._replace(paid=np.minimum(cap, col.paid), extra=np.minimum(cap, col.extra))

    def evaluate(self, row, jobs):
        if not row["running"]:
            return dict(baseline_s=0., active=0, columns=0, max_gap=0.,
                        **{mode+"_s": 0. for mode in MODES})
        base, items = zip(*(self.candidates(item, jobs[item["job"]]) for item in row["running"]))
        index = np.repeat(np.arange(len(items)), [len(c.paid) for c in items])
        c = Columns(*(np.concatenate(parts) for parts in zip(*items)))
        lower = np.asarray(base)
        safe = c.paid + EPS >= lower[index]
        masks = dict(anchor=c.stay, same_type=c.same_type, fixed=c.fixed, fixed_safe=c.fixed & safe,
                     compact=c.compact, compact_safe=c.compact & safe, elastic=slice(None),
                     elastic_safe=safe, elastic_extra=slice(None), direct_targets=c.direct)
        row_out = dict(baseline_s=fsum(base), active=len(items), columns=len(index), max_gap=0.)
        for name in MODES:
            mask = masks[name]
            gains = c.extra if name == "elastic_extra" else c.paid
            value, gap = dual(index[mask], c.start[mask], c.demand[mask], gains[mask], lower, self.budget)
            row_out[name+"_s"] = max(0., value-row_out["baseline_s"])
            row_out["max_gap"] = max(row_out["max_gap"], gap)
        for child, parent in PARENTS:
            require(row_out[child+"_s"] <= row_out[parent+"_s"] + 1e-4, f"Non-nested {child}/{parent}")
        return row_out


def dual(jobs, start, demand, progress, base, budget):
    """Minimize resource rents plus per-job offsets. Rebuild a feasible dual.

    For any nonnegative resource prices, the maximum surplus over each job's
    candidates is a valid free offset. Recompute these offsets from every
    included column and verify against the solver's primal assignment marginals.
    """
    n, k, size = len(jobs), len(budget), len(base)
    require(n > 0 and np.all(np.bincount(jobs, minlength=size) > 0), "Dropped an active job")
    indices = np.column_stack((start, start+1, start+2, jobs+k))
    values = np.column_stack((demand, np.ones(n)))
    constraints = csr_matrix((-values.ravel(), indices.ravel(), np.arange(0, 4*n+4, 4)),
                             shape=(n, k+size))
    objective = np.r_[budget, np.ones(size)]
    with warnings.catch_warnings():
        # SciPy forwards this native HiGHS setting verbatim.
        warnings.filterwarnings("ignore", message="Unrecognized options detected:.*threads", category=OptimizeWarning)
        ret = linprog(objective, A_ub=constraints, b_ub=-progress,
                      bounds=[(0, None)]*k + [(None, None)]*size, method="highs-ds",
                      options={"presolve": False, "threads": 1})
    require(ret.success, f"LP failed: {ret.message}")
    price = np.maximum(0., ret.x[:k])
    cost = np.einsum("ij,ij->i", demand, price[indices[:, :3]])
    best = np.full(size, -np.inf)
    np.maximum.at(best, jobs, progress-cost)
    upper = float(price @ budget + best.sum())
    weight = -ret.ineqlin.marginals
    used = -constraints.T @ weight
    require(weight.min() >= -1e-6 and np.all(used[:k] <= budget+1e-5)
            and np.all(abs(used[k:]-1.) <= 1e-6), "Fractional assignment failed independent budget check")
    gap = abs(float(upper-weight @ progress))
    require(gap < 1e-4 and upper >= base.sum()-1e-5, "Invalid dual certificate or missing incumbent")
    return upper, gap


def rows_for_run(item):
    base, cell, audited, old, oracle = item
    t0 = perf_counter()
    path = matrix.folder(base, cell)
    spec = matrix.inputs(base, cell)/matrix.SPEC
    for name in ("run.json", "metrics.json", "jobs.json", "rounds.jsonl.gz"):
        require(digest(path/name) == audited["artifact_sha256"][name], "Changed replay ledger")
    run = load_run(path)
    m = run.manifest
    require(signature(m, cell._fields) == tuple(cell)
            and m["freeze_sha256"] == audited["freeze_sha256"]
            and not m["capped"] and m["policy"] == "preview" and m["overhead"] == "arena"
            and m["topology_sha256"] == digest(spec) and m["catalog_sha256"] == digest(CATALOG)
            and m["input_map"] == "cards", "Unexpected conditions")
    lp = Relaxation(topology(spec), oracle, {x["model_key"] for x in run.jobs.values()},
                    read_json(CATALOG), m["cpu"], m["ram"])
    labels = dict(mix=cell.mix, load=cell.load, cpu=cell.cpu, seed=cell.seed)
    raw = []
    with gzip.open(path/"rounds.jsonl.gz", "rb") as f:
        for index, row in enumerate(map(loads, f)):
            require(row["round"] == index, "Nonsequential rounds")
            raw.append(dict(**labels, round=index, scope="submission" if index < m["rounds"] else "drain",
                            **lp.evaluate(row, run.jobs)))
    require(len(raw) == audited["rounds"] and sum(r["active"] for r in raw) == audited["active_job_rounds"],
            "Incomplete work")
    runs = []
    for scope in SCOPES:
        sub = [r for r in raw if scope == "all" or r["scope"] == scope]
        prev = old[scope]
        total = aggregate(sub)
        require(isclose(total["baseline_s"], float(prev["baseline_s"]), abs_tol=1e-5, rel_tol=1e-11),
                "Baseline changed relative to headroom audit")
        total.update(exchange_s=float(prev["paid_s"]), old_pool_s=float(prev["pool_upper_s"]))
        require(total["exchange_s"]-1e-4 <= total["anchor_s"] <= total["old_pool_s"]+1e-4,
                "Existing same-layout bounds contradicted")
        runs.append(dict(**labels, scope=scope, **percent(total)))
    require(isclose(runs[0]["baseline_s"], fsum(x["reference_seconds"] for x in run.jobs.values()),
                    rel_tol=1e-8, abs_tol=1e-4), "Completed work mismatch")
    print("Checked", path.name, len(raw), "rounds", round(perf_counter()-t0, 2), "s", flush=True)
    return raw, runs


def aggregate(rows):
    keys = ("baseline_s", *(mode+"_s" for mode in MODES))
    return dict(rounds=sum(r.get("rounds", 1) for r in rows), active=sum(r["active"] for r in rows),
                columns=sum(r["columns"] for r in rows), max_gap=max((r["max_gap"] for r in rows), default=0.),
                **{k: fsum(r[k] for r in rows) for k in keys})


def percent(total):
    base = total["baseline_s"]
    for name in ("exchange", "old_pool", *MODES):
        total[name+"_pct"] = 100*total[name+"_s"]/base if base else None
    return total


def select(base):
    frozen = digest(base/"freeze.json")
    audit = read_json(base/"audit.json")
    checks = read_json(base/"checks.json")
    heads = read_json(base/"headroom.json")
    require(frozen == audit["freeze_sha256"] == heads["freeze_sha256"]
            and heads["audit_sha256"] == digest(base/"audit.json")
            and checks["files"]["headroom_runs.csv"] == digest(base/"headroom_runs.csv")
            and audit["complete_matrix"] and audit["cells"] == len(matrix.CELLS)
            and not audit["budget_violations"] and not audit["rate_mismatches"],
            "Need verified Task 3.7 ledgers")
    records = {r["run"]: r for r in audit["runs"]}
    require(len(records) == len(matrix.CELLS), "Missing or duplicate runs")
    gpu_path = ORACLE/"gpu_rates.json"
    require(audit["gpu_rates_sha256"] == digest(gpu_path), "Oracle drift")
    oracle = read_json(gpu_path)
    old = defaultdict(dict)
    with (base/"headroom_runs.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in (*GROUP, "seed"))
            old[key][r["scope"]] = r
    items = []
    for case in CASES:
        for seed in matrix.SEEDS:
            cell = matrix.Cell(*case, False, seed, "preview")
            require(cell in matrix.CELLS, "Missing frozen cell")
            path = matrix.folder(base, cell)
            checked = records[path.name]
            require(signature(checked, cell._fields) == tuple(cell) and checked["freeze_sha256"] == frozen,
                    "Mislabeled audit")
            items.append((base, cell, checked, old[(*case, seed)], oracle))
    return items


def summaries(runs):
    output = []
    for case in CASES:
        for scope in SCOPES:
            sub = [r for r in runs if signature(r, GROUP) == case and r["scope"] == scope]
            require(sorted(r["seed"] for r in sub) == list(matrix.SEEDS), "Incomplete scenario")
            total = aggregate(sub)
            total.update(exchange_s=fsum(r["exchange_s"] for r in sub),
                         old_pool_s=fsum(r["old_pool_s"] for r in sub))
            stats = percent(total)
            for mode in MODES:
                vals = [r[mode+"_pct"] for r in sub if r[mode+"_pct"] is not None]
                stats[mode+"_min_pct"] = min(vals, default=None)
                stats[mode+"_max_pct"] = max(vals, default=None)
            output.append(dict(zip(GROUP, case), scope=scope, seeds=len(sub), **stats))
    return output


def save(base, out, results, elapsed):
    raw = [r for data, _ in results for r in data]
    rows = [r for _, data in results for r in data]
    summary = summaries(rows)
    sample = matrix.Cell(*CASES[0], False, matrix.SEEDS[0], "preview")
    nodes = topology(matrix.inputs(base, sample)/matrix.SPEC)
    rates = read_json(ORACLE/"gpu_rates.json")
    models = {name.replace("__", "_")+"_"+str(batch) for name, batch, _ in matrix.TYPES}
    widths, slots, layouts = inventory(nodes, rates, models)
    catalog = {model: dict(valid=len(options), physical_exclusions=len(rates[model])-len(options),
                           direct=sum(x.direct for x in options.values()), compact=sum(x.compact for x in options.values()),
                           multi_node=sum(x.nodes > 1 for x in options.values()), keys=sorted(options))
               for model, options in layouts.items()}
    out.mkdir(parents=True, exist_ok=True)
    tables = {"bound_rounds.csv": raw, "bound_runs.csv": rows, "bound_summary.csv": summary}
    for name, table in tables.items():
        write_csv(out/name, table)
    write_json(out/"bound.json", dict(
        cases=CASES, runs=len(results), rounds=len(raw), active_job_rounds=sum(r["active"] for r in raw),
        seconds=elapsed, worst_duality_gap_s=max(r["max_gap"] for r in raw), scipy=scipy.__version__,
        numpy=np.__version__, node_widths=widths, cards_by_type=slots, layouts=catalog,
        sources={p.name: digest(p) for p in (base/"audit.json", base/"freeze.json", base/"headroom_runs.csv",
                 ORACLE/"gpu_rates.json", CATALOG, Path(__file__), Path(matrix.__file__),
                 Path(__file__).with_name("task3_7_headroom.py"))}, output_sha256={k:digest(out/k) for k in tables},
        summaries=[r for r in summary if r["scope"] == "all"],
        definition="One-round upper bounds over all recorded Preview active jobs, summed independently "
                   "through drain. _s values except baseline_s are EXTRA reference service seconds. _pct "
                   "is 100 times extra divided by recorded service. No JCT inference or state propagation.",
        LP="One unit of fractional layout/quota choices per active job, with GPU, CPU and cache capacities "
           "separate for each GPU type. Physical node counts and per-node width/host capacities constrain "
           "each candidate individually. Joint placement, integrality, online search, migration limits and "
           "inter-round consistency are relaxed. Multi-node bottleneck <= card-weighted service of local "
           "quota options. Cache tiers above 125 GB and dominated same-layout quotas add no progress. "
           "Dual prices projected nonnegative, per-job offsets independently reconstructed from all columns. "
           "Primal resource usage and objective gap independently checked.",
        costs="Keep incumbent debit on its current (type, count, locality). Otherwise charge min(10*new cards,40) "
              "once. Identity-only movements are free in the LP. elastic_extra instead charges for changes "
              "on top of recorded debit. Each job's service is capped at remaining work and normalized by "
              "its recorded reference rate. K and original requested width stay fixed.",
        columns="anchor fixes type, count and locality. same_type fixes type only. fixed fixes actual total GPU "
                "count only. elastic permits all oracle layouts that fit. compact restricts changes to the "
                "minimum number of hosts. direct_targets allows only directly tabulated changes. All include "
                "incumbents even if fallback. _safe requires each selected column to deliver at least that "
                "job's observed one-round progress. exchange and old_pool are existing Task 3.7 diagnostics. "
                "All percent extrema are individual window results without reweighting."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    require(args.workers > 0, "Need positive workers")
    base = args.base.resolve()
    started = perf_counter()
    items = select(base)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(rows_for_run, items))
    save(base, args.out.resolve(), results, perf_counter()-started)


if __name__ == "__main__":
    main()
