"""Verify Task 4.4 directly from the 112 job ledgers using only the standard library."""
import argparse
from bisect import bisect_left, bisect_right
import csv
from hashlib import sha256
from itertools import permutations
import json
from math import fsum, isclose
from pathlib import Path
from random import Random


BASE = Path(__file__).resolve().parents[1] / "results" / "task4_4"
SEEDS = tuple(range(4601, 4609))
WIDTH = 320
FACTORS = ("resource", "arrival", "restart")
# Identify each treatment by its set of enabled switches, independently of the worker.
CUBE = {frozenset(names.split()): arm for names, arm in (
    ("", "share"), ("resource", "resource"), ("arrival", "arrival"), ("restart", "order_only"),
    ("resource arrival", "resource_arrival"), ("resource restart", "resource_restart"),
    ("arrival restart", "both"), ("resource arrival restart", "priority"))}
REMOVALS = ("no_cpu", "no_cache", "no_host", "no_preview", "no_cross", "no_transfer")
POLICIES = (*CUBE.values(), *REMOVALS)
INPUTS = ("job", "arrive_round", "batch", "model_key", "input_iter", "family", "requested_gpus",
          "k_samples_per_s", "reference_seconds", "reference_device_key", "reference_source", "template")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def indexed(path, keys):
    result = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, strict=True):
            identity = tuple(row[k] for k in keys)
            require(identity not in result, f"Duplicate {path.name}: {identity}")
            result[identity] = row
    return result


def check(row, field, expected):
    value = row[field]
    ok = value == "" if expected is None else isclose(float(value), expected, rel_tol=1e-10, abs_tol=1e-8)
    if not ok:
        label = tuple(row.get(k) for k in ("policy", "control", "seed", "factor"))
        raise ValueError(f"{label} {field} got {value}, expected {expected}")


def location(base, policy, seed):
    archive = base.parent / "task4_3"
    if policy == "share":
        return archive / "holdout" / "runs" / f"m30_l3_c6_free_s{seed}_share"
    parent = {"priority": archive, "order_only": archive / "order_only"}.get(policy, base)
    return parent / "runs" / f"m30_l3_c6_s{seed}_{policy}"


def ledgers(base):
    audit = json.loads((base / "audit.json").read_bytes())
    require(audit["complete_matrix"] and audit["runs"] == len(audit["files"]) == 112
            and audit["jobs"] == 112 * WIDTH and audit["rate_mismatches"] == audit["budget_violations"] == 0
            and audit["freeze_sha256"] == digest(base / "freeze.json")
            and audit["addendum_sha256"] == digest(base / "addendum.json"), "Missing or stale audit")
    blocks = {p: [] for p in POLICIES}
    for seed in SEEDS:
        ids = None
        for p in POLICIES:
            folder = location(base, p, seed)
            payload = (folder / "jobs.json").read_bytes()
            require(sha256(payload).hexdigest() == audit["files"][folder.name]["jobs.json"],
                    f"Changed job ledger: {folder}")
            rows = sorted(json.loads(payload), key=lambda r: r["job"])
            require(len(rows) == WIDTH and len({j["job"] for j in rows}) == WIDTH, f"Bad jobs: {folder}")
            signature = [tuple(r[k] for k in INPUTS) for r in rows]
            if ids is None:
                ids = signature
            require(ids == signature, f"Unpaired jobs: {folder}")
            block = []
            for r in rows:
                arrived = 300 * (1 + r["arrive_round"])
                jct = r["completion_time_s"] - arrived
                q = r["queue_s"]
                require(r["remaining_iterations"] == r["debt_s"] == 0 and jct == r["jct_s"]
                        and jct % 300 == q % 300 == 0 and 0 <= r["start_time_s"]-arrived <= q < jct,
                        f"Clock or completion mismatch: {folder}/{r['job']}")
                block.append((jct, q))
            blocks[p].append(block)
    return blocks


def draws(n):
    rng = Random(3301)
    return [rng.choices(range(n), k=n) for _ in range(5000)]


def series(blocks, indices):
    """Compute exact nearest ranks from per-window cumulative counts, including repeated draws."""
    result = {}
    n = len(blocks)
    width = len(blocks[0])
    require(width and all(len(w) == width for w in blocks), "Unmatched window sizes")
    for axis, name in enumerate(("jct", "queue")):
        ordered = [sorted(row[axis] for row in w) for w in blocks]
        values = sorted({x for w in ordered for x in w})
        counts = [tuple(bisect_right(w, x) for w in ordered) for x in values]
        totals = list(map(sum, ordered))
        means, tails = [], []
        for draw in indices:
            jobs = width * len(draw)
            means.append(sum(totals[i] for i in draw) / jobs)
            rank = (95 * jobs + 99) // 100
            pos = bisect_left(counts, rank, key=lambda row: sum(row[i] for i in draw))
            tails.append(values[pos])
        result["mean_" + name], result["p95_" + name] = means, tails
    return result


def ci(sample):
    require(len(sample) == 5000, "Expected 5,000 resamples")
    if None in sample:
        return None, None
    ordered = sorted(sample)
    return ordered[124], ordered[4874]


def compare(row, x, y, i):
    """Check all four location and tail metrics if the corresponding columns exist."""
    for metric in x:
        a, b = x[metric][i], y[metric][i]
        key = metric + "_s"
        if metric != "p95_queue" or key in row:
            check(row, key, a)
        values = {"control_" + key: b, metric + "_saved_s": b-a,
                  metric + "_gain_pct": 100*(b-a)/b if b else None}
        for k, v in values.items():
            if k in row or k == "mean_jct_gain_pct":
                check(row, k, v)
    for k, v in (("mean_run_s", x["mean_jct"][i]-x["mean_queue"][i]),
                 ("jobs", WIDTH if i else WIDTH*len(SEEDS))):
        if k in row:
            check(row, k, v)


def intervals(row, x, y):
    start = 1 + len(SEEDS)
    for metric in x:
        a, b = x[metric][start:], y[metric][start:]
        delta = [v-u for u, v in zip(a, b, strict=True)]
        gain = [100*d/v if v else None for d, v in zip(delta, b)]
        for suffix, sample in (("_saved_s", delta), ("_gain_pct", gain)):
            low, high = ci(sample)
            for sub, value in (("lo95", low), ("hi95", high)):
                key = f"{metric}{suffix}_{sub}"
                if key in row:
                    check(row, key, value)
                if metric == "mean_jct" and suffix == "_gain_pct":
                    check(row, sub, value)


def shapley(means):
    """Average marginal savings along each of the six paths from Share to Priority."""
    values = {f: [] for f in FACTORS}
    for order in permutations(FACTORS):
        enabled = frozenset()
        for f in order:
            added = enabled | {f}
            values[f].append(means[CUBE[enabled]] - means[CUBE[added]])
            enabled = added
    saved = {f: fsum(v)/6 for f, v in values.items()}
    require(isclose(fsum(saved.values()), means["share"] - means["priority"], abs_tol=1e-8),
            "Contributions do not reconstruct the total")
    return {f: dict(saved_s=v, contribution_pp=100*v/means["share"]) for f, v in saved.items()}


def verify(base):
    names = ("summary.csv", "pairs.csv", "shapley.csv", "audit.json", "freeze.json", "addendum.json")
    hashes = {name: digest(base / name) for name in names}
    summary = indexed(base / "summary.csv", ("policy", "control"))
    pairs = indexed(base / "pairs.csv", ("policy", "control", "seed"))
    contributions = indexed(base / "shapley.csv", ("factor",))
    edges = {(CUBE[s], CUBE[s-{f}]) for s in CUBE for f in s}
    needed = edges | {("priority", "share")} | {("priority", p) for p in REMOVALS}
    require(needed <= summary.keys() and all(p in POLICIES and c in POLICIES and p != c
                                            for p, c in summary), "Invalid ablation comparisons")
    require(pairs.keys() == {(p, c, str(s)) for p, c in summary for s in SEEDS}, "Incomplete pairs")
    require(contributions.keys() == {(f,) for f in FACTORS}, "Invalid factors")
    data = ledgers(base)
    n = len(SEEDS)
    indices = [list(range(n)), *[[i] for i in range(n)], *draws(n)]
    results = {p: series(data[p], indices) for p in POLICIES}
    for (p, c), row in summary.items():
        x, y = results[p], results[c]
        compare(row, x, y, 0)
        intervals(row, x, y)
        for i, seed in enumerate(SEEDS, 1):
            compare(pairs[p, c, str(seed)], x, y, i)
    pooled = {p: {k+"_s": v[0] for k, v in results[p].items()} for p in POLICIES}
    effects = shapley({p: r["mean_jct_s"] for p, r in pooled.items()})
    for f, values in effects.items():
        for k, v in values.items():
            check(contributions[f,], k, v)
    require(hashes == {name: digest(base / name) for name in names}, "Inputs changed during verification")
    return dict(verified=True, runs=112, jobs=112*WIDTH, jobs_per_policy=n*WIDTH, seeds=SEEDS,
                comparisons=len(summary), paired_windows=len(pairs), bootstrap_draws=5000,
                bootstrap_seed=3301, shapley_permutations=6, pooled=pooled, shapley=effects,
                inputs_sha256=hashes, verifier_sha256=digest(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    base = parser.parse_args().base.resolve()
    report = verify(base)
    (base / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Verified", report["runs"], "ledgers,", report["comparisons"], "contrasts,",
          report["paired_windows"], "paired windows and six Shapley paths")
