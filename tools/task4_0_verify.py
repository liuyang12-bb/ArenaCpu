"""Read-only Task 4.0 cross-check. Recompute all-policy contrasts without the analysis module."""
import argparse
import csv
from math import isclose
from pathlib import Path
from random import Random

import numpy as np

from task2_8_prepare import digest, read_json
from task3_1_audit import require
import task4_0_matrix as matrix


COUNTS = {"dev": 48, "test": 96, "stream": 12}
FILES = ("jobs.json", "metrics.json", "run.json", "rounds.jsonl.gz")
INPUTS = ("job", "arrive_round", "model_key", "batch", "input_iter", "requested_gpus", "template")
METRICS = ("mean_jct", "p95_jct", "mean_queue", "p95_queue")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def indexed(path, fields, stage):
    records = {}
    for r in table(path):
        key = tuple(r[k] for k in fields)
        require(key not in records and r["stage"] == stage and r.get("scope", "all") == "all",
                f"Duplicate or unexpected {path.name} row {key}")
        records[key] = r
    return records


def check(row, key, expected):
    actual = row[key]
    if expected is None:
        ok = actual in (None, "")
    elif isinstance(expected, (bool, str)):
        ok = str(expected) == str(actual)
    else:
        ok = isclose(float(actual), expected, abs_tol=1e-8, rel_tol=1e-10)
    require(ok, f"{key} mismatch, got {actual}, expected {expected}")


def stats(jobs):
    result = dict(jobs=len(jobs))
    for key in ("jct_s", "queue_s"):
        values = sorted(r[key] for r in jobs)
        result["mean_"+key] = sum(values)/len(values)
        result["p95_"+key] = values[(95*len(values)+99)//100-1]
    return result


def contrast(row, new, control):
    a, b = stats(new), stats(control)
    check(row, "jobs", len(new))
    for k in METRICS:
        x, y = a[k+"_s"], b[k+"_s"]
        check(row, k+"_s", x)
        check(row, "control_"+k+"_s", y)
        check(row, k+"_reduction_s", y-x)
        check(row, k+"_gain_pct", 100*(y-x)/y if y else None)
    delta = [r["jct_s"]-s["jct_s"] for r, s in zip(new, control, strict=True)]
    check(row, "faster", sum(d < 0 for d in delta))
    check(row, "equal", delta.count(0))
    check(row, "slower", sum(d > 0 for d in delta))
    x, y = (sum(j["jct_s"] for j in jobs) for jobs in (new, control))
    check(row, "meets_target", 5*x < 4*y)
    check(row, "exceeds_25pct", 4*x < 3*y)
    return (5*x < 4*y, *(b[k+"_s"]-a[k+"_s"] for k in METRICS[:3]))


def draws(n):
    rng = Random(3301)
    return np.array([rng.choices(range(n), k=n) for _ in range(5000)])


def resample(blocks, indices):
    """Equal-sized windows. Apply each draw directly to ordered jobs for exact pooled P95."""
    n, width = len(blocks), len(blocks[0])
    require(all(len(block) == width for block in blocks), "Unequal window sizes")
    multiplicity = np.column_stack([(indices == i).sum(axis=1) for i in range(n)])
    result = {}
    for name in ("jct", "queue"):
        data = np.array([[j[name+"_s"] for j in window] for window in blocks])
        result["mean_"+name] = data.sum(axis=1)[indices].sum(axis=1)/data.size
        order = np.argsort(data, axis=None)
        cdf = np.cumsum(multiplicity[:, order//width], axis=1, dtype=np.int32)
        positions = np.argmax(cdf*100 >= 95*data.size, axis=1)
        result["p95_"+name] = data.ravel()[order[positions]]
    return result


def check_intervals(row, policy, ref):
    for k in METRICS:
        delta = ref[k]-policy[k]
        for metric, sample in (("_reduction_s", delta), ("_gain_pct", 100*delta/ref[k] if np.all(ref[k]) else None)):
            limits = [None, None] if sample is None else np.sort(sample)[[124, 4874]]
            check(row, k+metric+"_lo95", limits[0])
            check(row, k+metric+"_hi95", limits[1])


def verify_table(base, plan, analysis, data):
    stage = plan["stage"]
    summary = indexed(base/"summary.csv", ("mix", "policy", "control"), stage)
    pairs = indexed(base/"pairs.csv", ("mix", "policy", "control", "seed"), stage)
    runs = indexed(base/"runs.csv", ("mix", "policy", "seed"), stage)
    policies, seeds = plan["policies"], plan["seeds"]
    contrasts = [(p, c) for p in policies for c in ("share", "native") if p != "share" and p != c]
    require(len(summary) == len(plan["mixes"])*len(contrasts) and len(pairs) == len(summary)*len(seeds)
            and len(runs) == len(data), "Unexpected table size")
    indices = draws(len(seeds))
    for mix in plan["mixes"]:
        blocks = {p: [data[mix, p, s] for s in seeds] for p in policies}
        pooled = {p: [j for window in blocks[p] for j in window] for p in policies}
        samples = {p: resample(blocks[p], indices) for p in policies}
        for p in policies:
            for seed in seeds:
                for name, expected in stats(data[mix, p, seed]).items():
                    check(runs[str(mix), p, str(seed)], name, expected)
        for p, control in contrasts:
            key = (str(mix), p, control)
            row = summary[key]
            contrast(row, pooled[p], pooled[control])
            check_intervals(row, samples[p], samples[control])
            per_seed = [contrast(pairs[key+(str(s),)], data[mix, p, s], data[mix, control, s]) for s in seeds]
            hits, *columns = zip(*per_seed)
            check(row, "pairs", len(seeds))
            check(row, "target_hits", sum(hits))
            check(row, "descriptive_intervals", stage != "test")
            for k, values in zip(("mean_jct", "p95_jct", "queue"), columns, strict=True):
                check(row, k+"_wins", sum(d > 0 for d in values))
                check(row, k+"_ties", values.count(0))
                check(row, k+"_losses", sum(d < 0 for d in values))
    p = plan["primary"]
    row = summary[str(p["mix"]), p["policy"], p["control"]]
    require(set(row) == set(analysis["primary"]), "Incomplete primary row")
    for name, value in analysis["primary"].items():
        check(row, name, value)


def verify_stage(base, arena, stage):
    plan = matrix.verify(base, arena)
    audit, analysis = read_json(base/"audit.json"), read_json(base/"analysis.json")
    cells = matrix.cells(plan)
    paths = {c: matrix.folder(base, c) for c in cells}
    require(plan["stage"] == analysis["stage"] == stage and analysis["seeds"] == plan["seeds"]
            and analysis["runs"] == len(paths) == plan["cells"] == COUNTS[stage]
            and analysis["freeze_sha256"] == audit["freeze_sha256"] == digest(base/"freeze.json")
            and analysis["audit_sha256"] == digest(base/"audit.json")
            and analysis["analyzer_sha256"] == digest(Path(__file__).with_name("task4_0_analysis.py")),
            f"{stage}: incomplete or stale analysis")
    require(audit["complete_matrix"] and not audit.get("budget_violations") and not audit.get("rate_mismatches")
            and set(audit["files"]) == {p.name for p in paths.values()}
            and len(audit["files"]) == len(paths), f"{stage}: missing or invalid audits")
    if "csv_sha256" in audit:
        require(digest(base/"audit.csv") == audit["csv_sha256"], "Changed audit table")
    for name in ("summary.csv", "pairs.csv", "runs.csv"):
        require(digest(base/name) == analysis["output_sha256"][name], f"Changed {name}")
    data, inputs, ids = {}, {}, {}
    for c, path in paths.items():
        for name in FILES:
            require(digest(path/name) == audit["files"][path.name][name], f"Changed {path.name}/{name}")
        manifest = read_json(path/"run.json")
        require(all(manifest[k] == v for k, v in c._asdict().items()) and
                manifest["freeze_sha256"] == digest(path.parent.parent/"freeze.json"), "Replay identity mismatch")
        jobs = sorted(read_json(path/"jobs.json"), key=lambda r: r["job"])
        require(len(jobs) == len({r["job"] for r in jobs}) == plan["jobs"] and
                all(r["remaining_iterations"] == 0 and 0 <= r["queue_s"] < r["jct_s"] for r in jobs),
                f"Unfinished or duplicate jobs in {path.name}")
        signature = [tuple(r[k] for k in INPUTS) for r in jobs]
        require(signature == inputs.setdefault((c.mix, c.seed), signature), "Unpaired workload")
        data[c.mix, c.policy, c.seed] = jobs
        if c.policy == "share":
            rows = table(matrix.source(base, c)/matrix.hold.TRACE)
            raw = [r["job_id"] for r in rows]
            require(len(raw) == len(set(raw)) == plan["jobs"] and ids.setdefault(c.seed, raw) == raw,
                    "Duplicate or mismatched source jobs across mixes")
    verify_table(base, plan, analysis, data)
    means = {p: stats([job for s in plan["seeds"] for job in data[30, p, s]])["mean_jct_s"]
             for p in plan["policies"]}
    return plan, ids, means


def check_sources(dev, test, stream):
    unique = {}
    for phase, groups in (("dev", dev), ("test", test), ("stream", stream)):
        jobs = [j for window in groups.values() for j in window]
        unique[phase] = set(jobs)
        require(len(unique[phase]) == len(jobs), f"{phase}: overlapping windows")
    require(unique["test"].isdisjoint(unique["dev"]), "Development and test jobs overlap")
    seeds = sorted(test)
    require(len(seeds) == 2*len(stream), "Wrong number of stream source windows")
    for i, seed in enumerate(sorted(stream)):
        require(stream[seed] == test[seeds[2*i]]+test[seeds[2*i+1]], "Stream source pair mismatch")
    return {k: len(v) for k, v in unique.items()}


def verify(base=matrix.BASE, arena=matrix.ARENA):
    _, dev, means = verify_stage(base/"dev", arena, "dev")
    test_plan, test, _ = verify_stage(base, arena, "test")
    stream_plan, stream, _ = verify_stage(base/"stream", arena, "stream")
    counts = check_sources(dev, test, stream)
    winner = min(matrix.ARMS, key=means.get)
    selected = matrix.selection(base/"dev")
    require(winner == selected["winner"] and selected["means"] == {p: means[p] for p in matrix.ARMS}
            and all(plan["selection"] == selected and plan["primary"]["policy"] == winner
                    for plan in (test_plan, stream_plan)), "Selection did not match development jobs")
    print("Verified dev/test/stream cells", COUNTS, "winner", winner)
    print("Development and test source IDs are disjoint.", counts)
    print("Stream reuses the same test jobs in consecutive window pairs and adds no independent observations.")
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    parser.add_argument("--arena", type=Path, default=matrix.ARENA)
    args = parser.parse_args()
    verify(args.base.resolve(), args.arena.resolve())
