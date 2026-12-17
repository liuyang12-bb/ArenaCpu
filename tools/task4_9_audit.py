"""Independent Task 4.9 replay ledger audit. No calls to the new AP solver or simulator."""
import argparse
from collections import Counter
import gzip
import json
from math import isclose, isfinite, prod
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json
from task2_9_analyze import topology
from task3_1_analysis import load_run, measure
from task3_7_audit import check_jobs, primary
import task3_9_slots as slots
from task3_9_slots import check
from task4_5_audit import LaunchAudit
from task4_6_audit import available, nominal


BACKGROUND = ROOT / "results/task4_8/background"
PATCH_LOCK = Lock()
AP_FIELDS = {"ap", "best_ap", "scalar", "host_cap", "fraction"}


def positive(v):
    return type(v) in (int, float) and isfinite(v) and v > 0


def arrivals_and_slots(path, run):
    """Use the pinned 4.8 inputs and the multi-level admission audit with the 3.9 slot ledger."""
    m = run.manifest
    frozen = read_json(BACKGROUND / "freeze.json")
    src = BACKGROUND / "holdout/inputs" / f"m30_l3_s{m['seed']}"
    levels = BACKGROUND / "holdout/levels" / f"{m['mq_scenario']}_s{m['seed']}.json"
    trace, spec, labels = src / "simulate_trace_philly.csv", src / "sim_cluster_spec.json", src / "labels.json"
    meta = frozen["inputs"][src.name]
    for name, file in (("trace", trace), ("topology", spec), ("labels", labels)):
        check(digest(file) == m[name+"_sha256"] == meta[name+"_sha256"], "Changed " + name)
    check(digest(levels) == frozen["levels"][levels.name] == m["levels_sha256"]
          and m["mq_period"] == frozen["periods"][m["mq_scenario"]], "Changed priority inputs")
    check(m["rounds"] == meta["rounds"] and run.origin == 300 and m["skip_rounds"] == 0
          and len(run.jobs) == meta["jobs"] == 320 and m["group"] in ("B", "D")
          and (m["cpu"], m["ram"], m["supply"]) == (6, 62.5, 1), "Changed workload or resources")
    for file in ("slots.jsonl.gz", "queues.json"):
        check(digest(path/file) == m[file.split(".")[0]+"_sha256"], "Changed " + file)
    nodes = topology(spec)
    oracle = primary.ORACLE / "gpu_rates.json"
    catalog = primary.CATALOG
    check(digest(oracle) == frozen["oracle"]["gpu_rates_sha256"]
          and digest(catalog) == frozen["oracle"]["catalog_sha256"] == m["catalog_sha256"],
          "Changed priority reference")
    rates, profile = available(read_json(oracle), m["group"] == "D"), read_json(catalog)
    seconds = {name: nominal(job, rates, profile, True) for name, job in run.jobs.items()}
    callback = LaunchAudit(run.jobs, read_json(levels), m["mq_period"], m["queue_mode"],
                           seconds, read_json(path / "queues.json"))
    # The earlier auditors use module-level callbacks. Keep their patch scopes disjoint.
    with PATCH_LOCK:
        check_jobs(run, primary.source_rows(trace), nodes, read_json(labels), rates)
        with patch.object(slots, "phases", callback):
            stats = slots.verify_slots(path, nodes)
    callback.finish(stats, run.origin)
    return nodes, stats


def check_service(e, width, prior, label):
    """A locked AP may change on a charged slot acquisition or an uncharged shrink."""
    check(AP_FIELDS <= e.keys(), label+" missing AP evidence")
    ap, best = e["ap"], e["best_ap"]
    gpu, scalar, cap, f = e["gpu_samples_per_s"], e["scalar"], e["host_cap"], e["fraction"]
    check((ap is None) == (best is None), label+" incomplete AP evidence")
    for plan in (ap, best):
        if plan is not None:
            check(isinstance(plan, list) and len(plan) == 3
                  and all(type(x) is int and x > 0 for x in plan) and prod(plan) == width,
                  label+" invalid parallel degrees")
    if not e["changed"]:
        check(prior is not None and (width < prior[0] or (width, ap) == prior), label+" unpaid AP switch")
    check(positive(scalar) and gpu <= scalar + 1e-9
          and (ap != best or isclose(gpu, scalar, rel_tol=1e-12)), label+" invalid GPU anchor")
    check(positive(f) and f <= 1 and (cap is None or (ap is not None and positive(cap))),
          label+" invalid service factors")
    expected = gpu*f if cap is None else min(gpu*f, cap)
    check(isclose(e["effective_samples_per_s"], expected, rel_tol=1e-12), label+" effective rate")


def resources(path, run, nodes, stats, legacy):
    """Cross-check node budgets, final service, and card-round accounting in a second pass."""
    m, metrics = run.manifest, run.metrics
    previous, last = {}, {}
    by_gpu, by_template, by_lookup = Counter(), Counter(), Counter()
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        for tick, line in enumerate(stream):
            row = json.loads(line)
            current, cpu, ram, slots_used = {}, Counter(), Counter(), Counter()
            for e in row["running"]:
                name = e["job"]
                label = f"{path.name} round {tick} {name}"
                width = 0
                for node, cards, c, r in e["nodes"]:
                    check(positive(c) and positive(r), label+" invalid CPU or memory quota")
                    cpu[node] += c
                    ram[node] += r
                    slots_used[node] += cards
                    width += cards
                g, v = e["gpu_samples_per_s"], e["effective_samples_per_s"]
                check(positive(g) and positive(v) and v <= g + 1e-9, label+" invalid service")
                if legacy:
                    check(AP_FIELDS.isdisjoint(e), label+" not a legacy ledger")
                else:
                    check_service(e, width, previous.get(name), label)
                current[name] = (width, e.get("ap"))
                last[name] = v / run.jobs[name]["batch"]
                by_gpu[e["gpu"]] += width
                by_template[run.jobs[name]["template"]] += width
                by_lookup[e["evidence"]] += width
            for node, used in slots_used.items():
                capacity = nodes[node][1]
                check(used <= capacity and cpu[node] <= m["cpu"]*capacity + 1e-8
                      and ram[node] <= m["ram"]*capacity + 1e-8, f"round {tick} {node} over capacity")
            previous = current
    check(tick+1 == stats["slot_decisions"] + stats["slot_quiet_rounds"] == metrics["rounds"],
          "Wrong replay duration")
    check(by_lookup.keys() <= {"exact", "native_fallback"} and sum(by_gpu.values()) == stats["slot_gpu_rounds"]
          and (m["group"] == "B" or not by_lookup["native_fallback"]), "Inconsistent GPU coverage")
    for name, counts in (("gpu", by_gpu), ("template", by_template), ("lookup", by_lookup)):
        check(counts == metrics["gpu_rounds_by_"+name], "Changed card-round totals by "+name)
    for name, job in run.jobs.items():
        check(isclose(last[name], job["rate_iterations_per_s"], rel_tol=1e-12), name+" final service")


def _verify(path, legacy):
    path = Path(path)
    run = load_run(path)
    check({"mean_jct_s", "p95_jct_s", "mean_queue_s"} <= run.metrics.keys(), "Incomplete metric summary")
    nodes, stats = arrivals_and_slots(path, run)
    resources(path, run, nodes, stats, legacy)
    return dict(stats, rounds=run.metrics["rounds"], **measure(list(run.jobs.values())))


def verify(path: Path) -> dict:
    """Check one completed 4.9 replay, raising on any mismatch."""
    return _verify(path, legacy=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="+")
    parser.add_argument("--legacy", action="store_true", help="Only for 4.8 S4 regressions without AP fields")
    args = parser.parse_args()
    for path in args.path:
        print(json.dumps(dict(run=path.name, **_verify(path, args.legacy)), allow_nan=False))
