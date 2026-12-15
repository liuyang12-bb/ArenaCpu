"""Check the multiqueue experiment from job ledgers, independently of its analysis code."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from task4_4_verify import INPUTS, check, ci, digest, draws, indexed, require, series


BASE = Path(__file__).resolve().parents[1] / "results" / "task4_5"
TIMES = ("mean_jct", "p95_jct", "mean_queue", "p95_queue")
WIDTH = 320
SEEDS = tuple(range(4601, 4609))
SCENARIOS = {"balanced": (106, 108, 106), "ordinary": (32, 224, 64), "high": (128, 128, 64),
             "fast": (106, 108, 106), "slow": (106, 108, 106)}
POLICIES = ("share_fifo", "share_backfill", "share_short", "joint_fifo", "joint_backfill", "joint_short")
CONTRASTS = (tuple((p, "share_fifo") for p in POLICIES[1:]) +
             (("joint_short", "share_short"), ("joint_backfill", "share_backfill"),
              ("joint_short", "joint_fifo"), ("joint_backfill", "joint_fifo"),
              ("joint_short", "joint_backfill")))
LEVELS = (1, 2, 3)
ALIASES = {f"job_{i:03}" for i in range(1, WIDTH+1)}


def clocks(row):
    """Recover elapsed seconds from the fixed simulation epoch and the completion clock."""
    start = 300 * (1 + row["arrive_round"])
    jct = row["completion_time_s"] - start
    initial = row["start_time_s"] - start
    wait = row["queue_s"]
    require(row["debt_s"] == row["remaining_iterations"] == 0
            and row["jct_s"] == jct and 0 <= initial <= wait < jct
            and initial % 300 == wait % 300 == jct % 300 == 0, f"Bad timing: {row['job']}")
    return jct, wait, initial


def paired_counts(a, b):
    """Match by job ID within windows, never by observed completion order."""
    require(a.keys() == b.keys() and a, "Incomplete job pairing")
    faster = equal = slower = worse = delay = 0
    for key, (jct, q, _) in a.items():
        ref, wait, _ = b[key]
        faster += jct < ref
        equal += jct == ref
        slower += jct > ref
        worse += 10*jct > 11*ref
        delay += q > wait
    return dict(jobs=len(a), faster=faster, equal=equal, slower=slower,
                slower_over_10pct=worse, queue_worse=delay)


def metrics(block):
    """A pooled point estimate, with P95 from all observations in the group."""
    n = len(block)
    require(n > 0, "Empty job group")
    rank = (95*n + 99)//100 - 1
    jct, queue, first = zip(*block.values())
    return dict(mean_jct=sum(jct)/n, p95_jct=sorted(jct)[rank],
                mean_queue=sum(queue)/n, p95_queue=sorted(queue)[rank],
                mean_initial_wait=sum(first)/n, mean_resume_wait=(sum(queue)-sum(first))/n,
                mean_run=(sum(jct)-sum(queue))/n)


def gain(a, b):
    return 100*(b-a)/b if b else None


def point(row, a, b):
    """Verify the two absolute means as well as the denominator of each reported reduction."""
    x, y = metrics(a), metrics(b)
    values = paired_counts(a, b)
    values.update(total=sum(z[0] for z in a.values()), control_total=sum(z[0] for z in b.values()),
                  queued=sum(z[1] > 0 for z in a.values()), control_queued=sum(z[1] > 0 for z in b.values()))
    for k in x:
        values[k+"_s"] = x[k]
        values["control_"+k+"_s"] = y[k]
        values[k+"_saved_s"] = y[k]-x[k]
        values[k+"_gain_pct"] = gain(x[k], y[k])
        values[k+"_pp"] = 100*(y[k]-x[k])/y["mean_jct"]
    values.update(gain_pct=values["mean_jct_gain_pct"], saved_s=values["mean_jct_saved_s"])
    for k, v in values.items():
        if k in row or k in ("jobs", "mean_jct_s", "mean_jct_gain_pct", "mean_queue_s", "p95_jct_s"):
            check(row, k, v)
    return values


def bootstrap(row, policy, control):
    for metric in TIMES:
        x, y = policy[metric], control[metric]
        require(len(x) == len(y) == 5000, "Incomplete bootstrap")
        saved = [b-a for a, b in zip(x, y)]
        pct = [gain(a, b) for a, b in zip(x, y)]
        for name, samples in (("_saved_s", saved), ("_gain_pct", pct)):
            for tag, value in zip(("lo95", "hi95"), ci(samples)):
                key = metric + name + "_" + tag
                if key in row:
                    check(row, key, value)
                if metric == "mean_jct" and name == "_gain_pct":
                    check(row, tag, value)


def window_stats(row, pairs):
    gains = [r["mean_jct_gain_pct"] for r in pairs]
    expected = dict(windows=len(pairs), bootstrap_draws=5000,
                    min_mean_jct_gain_pct=min(gains), max_mean_jct_gain_pct=max(gains),
                    median_window_gain_pct=median(gains))
    for name in TIMES:
        deltas = [r[name+"_saved_s"] for r in pairs]
        expected[name+"_wins"] = sum(d > 0 for d in deltas)
        expected[name+"_ties"] = deltas.count(0)
        expected[name+"_losses"] = sum(d < 0 for d in deltas)
    expected["wins"] = expected["mean_jct_wins"]
    for target in (20, 25, 30):
        expected[f"over{target}_hits"] = sum(g > target for g in gains)
    for key, value in expected.items():
        if key in row:
            check(row, key, value)


def labels_for(base, scenario, seed, reference):
    path = base / "levels" / f"{scenario}_s{seed}.json"
    labels = json.loads(path.read_bytes())
    require(labels.keys() == ALIASES and all(type(i) is int for i in labels.values())
            and Counter(labels.values()) == dict(zip(LEVELS, SCENARIOS[scenario])), f"Invalid labels: {path}")
    if scenario in ("fast", "slow"):
        require(labels == reference, f"Changed initial tiers in {scenario} for seed {seed}")
    return labels


def load(base, scenario, audit, reference, signatures):
    groups = {}
    ledgers = {p: [] for p in POLICIES}
    for seed in SEEDS:
        labels = labels_for(base, scenario, seed, reference.get(seed))
        if scenario == "balanced":
            reference[seed] = labels
        groups.update({(seed, alias): tier for alias, tier in labels.items()})
        for policy in POLICIES:
            run = f"{scenario}_s{seed}_{policy}"
            raw = (base / "runs" / run / "jobs.json").read_bytes()
            require(sha256(raw).hexdigest() == audit["files"][run]["jobs.json"], f"Changed ledger: {run}")
            rows = json.loads(raw)
            require(len(rows) == WIDTH and {r["job"] for r in rows} == ALIASES, f"Missing jobs: {run}")
            signature = {r["job"]: tuple(r[k] for k in INPUTS) for r in rows}
            require(signatures.setdefault(seed, signature) == signature, f"Input mismatches: {run}")
            ledgers[policy].append({(seed, r["job"]): clocks(r) for r in rows})
    return groups, ledgers


def tiers(block, groups):
    require(block.keys() == groups.keys(), "Tier labels do not match observed jobs")
    bins = {level: {} for level in LEVELS}
    for uid, timing in block.items():
        bins[groups[uid]][uid] = timing
    return {level: dict(jobs=len(values), **{k+"_s": v for k, v in metrics(values).items()})
            for level, values in bins.items()}


def scenario_check(scenario, ledgers, groups, summary, pairs, tier_table, indices):
    pooled = {p: {k: v for block in ledgers[p] for k, v in block.items()} for p in POLICIES}
    means = {}
    samples = {}
    for policy, block in pooled.items():
        require(len(block) == WIDTH*len(SEEDS), f"Duplicate IDs in {scenario}/{policy}")
        means[policy] = {k+"_s": v for k, v in metrics(block).items()}
        for level, values in tiers(block, groups).items():
            row = tier_table[scenario, policy, str(level)]
            for k, v in values.items():
                if k in row or k in ("jobs", "mean_jct_s", "p95_jct_s", "mean_queue_s"):
                    check(row, k, v)
        samples[policy] = series([list(w.values()) for w in ledgers[policy]], indices)
    for p, c in CONTRASTS:
        row = summary[scenario, p, c]
        point(row, pooled[p], pooled[c])
        windowed = [point(pairs[scenario, p, c, str(seed)], ledgers[p][i], ledgers[c][i])
                    for i, seed in enumerate(SEEDS)]
        window_stats(row, windowed)
        bootstrap(row, samples[p], samples[c])
    return means


def verify(base):
    sources = ("summary.csv", "pairs.csv", "tiers.csv", "audit.json", "freeze.json")
    files = [base / f for f in sources]
    files.extend(base / "levels" / f"{scenario}_s{seed}.json" for scenario in SCENARIOS for seed in SEEDS)
    hashes = {f.relative_to(base).as_posix(): digest(f) for f in files}
    freeze = json.loads((base / "freeze.json").read_bytes())
    require(tuple(freeze["seeds"]) == SEEDS and sorted(freeze["policies"]) == sorted(POLICIES)
            and sorted(freeze["scenarios"]) == sorted(SCENARIOS), "Unexpected study design")
    runs = {f"{s}_s{seed}_{p}" for s in SCENARIOS for p in POLICIES for seed in SEEDS}
    audit = json.loads((base / "audit.json").read_bytes())
    require(audit["complete_matrix"] and audit["files"].keys() == runs and audit["runs"] == len(runs)
            and audit["jobs"] == len(runs)*WIDTH and audit["freeze_sha256"] == hashes["freeze.json"]
            and audit["rate_mismatches"] == audit["budget_violations"] == 0, "Incomplete or stale audit")
    flags = ("scenario", "policy", "control")
    summary = indexed(base / "summary.csv", flags)
    pairs = indexed(base / "pairs.csv", flags + ("seed",))
    tier_table = indexed(base / "tiers.csv", ("scenario", "policy", "level"))
    require(summary.keys() == {(s, p, c) for s in SCENARIOS for p, c in CONTRASTS}, "Contrasts differ")
    require(pairs.keys() == {(*k, str(seed)) for k in summary for seed in SEEDS}, "Unexpected pairing")
    require(tier_table.keys() == {(s, p, str(k)) for s in SCENARIOS for p in POLICIES for k in LEVELS},
            "Unexpected initial-priority breakdown")
    indices = draws(len(SEEDS))
    reference, signatures, pooled = {}, {}, {}
    for s in SCENARIOS:
        groups, ledgers = load(base, s, audit, reference, signatures)
        pooled[s] = scenario_check(s, ledgers, groups, summary, pairs, tier_table, indices)
    require(all(digest(base / k) == v for k, v in hashes.items()), "Data changed during verification")
    return dict(verified=True, runs=len(runs), jobs=len(runs)*WIDTH, distinct_input_jobs=WIDTH*len(SEEDS),
                seeds=SEEDS, policies=POLICIES, scenarios=list(SCENARIOS), comparisons=len(summary),
                paired_windows=len(pairs), initial_tier_rows=len(tier_table), pooled=pooled,
                bootstrap_draws=len(indices), bootstrap_seed=3301, inputs_sha256=hashes,
                verifier_sha256=digest(Path(__file__)), helper_sha256=digest(Path(__file__).with_name("task4_4_verify.py")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    base = parser.parse_args().base.resolve()
    report = verify(base)
    (base / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Checked", report["runs"], "ledgers,", report["comparisons"], "contrasts,",
          report["paired_windows"], "paired windows and", report["initial_tier_rows"], "initial-tier rows")
