"""Read-only Task 4.2 verification from audit digests, submitted IDs and job histories."""
import argparse
from pathlib import Path

from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task3_7_matrix import TRACE
import task4_0_verify as prior
import task4_2_matrix as matrix


COUNTS = dict(dev=28, test=42, stream=7, recheck=112, pressure=28)


def verify_table(base, plan, analysis, data):
    """Recompute Share, Compact and Transfer contrasts without importing the analysis implementation."""
    stage, policies, seeds = plan["stage"], plan["policies"], plan["seeds"]
    summary = prior.indexed(base/"summary.csv", ("mix", "policy", "control"), stage)
    pairs = prior.indexed(base/"pairs.csv", ("mix", "policy", "control", "seed"), stage)
    runs = prior.indexed(base/"runs.csv", ("mix", "policy", "seed"), stage)
    contrasts = {(p, "share") for p in policies if p != "share"}
    contrasts.update((p, "compact") for p in policies if p not in ("share", "compact"))
    if "transfer" in policies:
        contrasts.update((p, "transfer") for p in policies if p not in ("share", "compact", "transfer"))
    require({tuple(x) for x in analysis["comparisons"]} == contrasts and
            len(summary) == len(plan["mixes"])*len(contrasts) and len(pairs) == len(summary)*len(seeds)
            and len(runs) == len(data), "Missing or extra comparisons")
    draws = prior.draws(len(seeds)) if len(seeds) > 1 else None
    for mix in plan["mixes"]:
        blocks = {p: [data[mix, p, seed] for seed in seeds] for p in policies}
        pools = {p: [j for block in blocks[p] for j in block] for p in policies}
        samples = {p: prior.resample(blocks[p], draws) for p in policies} if draws is not None else {}
        for p in policies:
            for seed in seeds:
                for k, v in prior.stats(data[mix, p, seed]).items():
                    prior.check(runs[str(mix), p, str(seed)], k, v)
        for policy, control in sorted(contrasts):
            key = str(mix), policy, control
            row = summary[key]
            prior.contrast(row, pools[policy], pools[control])
            if samples:
                prior.check_intervals(row, samples[policy], samples[control])
            else:
                require(row["mean_jct_gain_pct_lo95"] == row["mean_jct_gain_pct_hi95"] == "" and
                        row["lower95_exceeds_target"] == "" and
                        all(value == "" for key, value in row.items() if key.endswith(("_lo95", "_hi95"))),
                        "Single-window confidence interval must be blank")
            results = [prior.contrast(pairs[key+(str(s),)], data[mix, policy, s], data[mix, control, s])
                       for s in seeds]
            hits, *columns = zip(*results)
            prior.check(row, "pairs", len(seeds))
            prior.check(row, "target_hits", sum(hits))
            prior.check(row, "descriptive_intervals", stage != "test" or len(seeds) < 5)
            for k, values in zip(("mean_jct", "p95_jct", "queue"), columns, strict=True):
                prior.check(row, k+"_wins", sum(d > 0 for d in values))
                prior.check(row, k+"_ties", values.count(0))
                prior.check(row, k+"_losses", sum(d < 0 for d in values))
            for phase in ("submission", "drain"):
                seconds = [sum(j[phase+"_s"] for j in pools[p]) for p in (policy, control)]
                total = sum(j["jct_s"] for j in pools[control])
                prior.check(row, phase+"_pp", 100*(seconds[1]-seconds[0])/total)
    p = plan["primary"]
    primary = summary[str(p["mix"]), p["policy"], p["control"]]
    require(set(analysis["primary"]) == set(primary), "Incomplete primary row")
    for name, expected in analysis["primary"].items():
        prior.check(primary, name, expected)


def verify_stage(base, arena, stage):
    plan = matrix.verify(base, arena)
    audit, analysis = read_json(base/"audit.json"), read_json(base/"analysis.json")
    paths = {cell: matrix.folder(base, cell) for cell in matrix.cells(plan)}
    require(stage == plan["stage"] == analysis["stage"] and plan["seeds"] == analysis["seeds"]
            and plan["cells"] == len(paths) == len(plan["mixes"])*len(plan["seeds"])*len(plan["policies"])
            and analysis["runs"] == len(paths) == COUNTS[stage]
            and analysis["audit_sha256"] == digest(base/"audit.json")
            and analysis["freeze_sha256"] == audit["freeze_sha256"] == digest(base/"freeze.json")
            and analysis["analyzer_sha256"] == digest(Path(__file__).with_name("task4_2_analysis.py"))
            and analysis["inherited_analyzer_sha256"] == digest(Path(__file__).with_name("task4_1_analysis.py"))
            and analysis["ledger_sha256"] == digest(Path(__file__).with_name("task4_0_analysis.py")),
            f"{stage}: stale analysis")
    require(audit["complete_matrix"] and not audit.get("budget_violations") and not audit.get("rate_mismatches")
            and set(audit["files"]) == {p.name for p in paths.values()} and len(audit["files"]) == len(paths),
            f"{stage}: incomplete audit")
    if "csv_sha256" in audit:
        require(digest(base/"audit.csv") == audit["csv_sha256"], "Changed audit table")
    for name in ("summary.csv", "runs.csv", "pairs.csv"):
        require(analysis["output_sha256"][name] == digest(base/name), f"Changed {name}")
    data, matched, ids = {}, {}, {}
    for c, path in paths.items():
        for name in prior.FILES:
            require(digest(path/name) == audit["files"][path.name][name], f"Changed {path.name}/{name}")
        manifest = read_json(path/"run.json")
        require(all(manifest[k] == v for k, v in c._asdict().items())
                and manifest["freeze_sha256"] == digest(path.parent.parent/"freeze.json"), "Replay identity")
        jobs = sorted(read_json(path/"jobs.json"), key=lambda r: r["job"])
        require(len(jobs) == len({r["job"] for r in jobs}) == plan["jobs"], "Duplicate or missing jobs")
        identity = (manifest["rounds"], [tuple(j[k] for k in prior.INPUTS) for j in jobs])
        require(matched.setdefault((c.mix, c.seed), identity) == identity, "Unpaired inputs")
        for j in jobs:
            horizon = (manifest["rounds"]-j["arrive_round"])*300
            require(horizon > 0 and 0 <= j["queue_s"] < j["jct_s"] and j["remaining_iterations"] == 0,
                    "Invalid job lifetime")
            j["submission_s"] = min(j["jct_s"], horizon)
            j["drain_s"] = j["jct_s"]-j["submission_s"]
        data[c.mix, c.policy, c.seed] = jobs
        if c.policy == "share":
            raw = [j["job_id"] for j in prior.table(matrix.source(base, c)/TRACE)]
            require(len(raw) == len(set(raw)) == plan["jobs"] and ids.setdefault(c.seed, raw) == raw,
                    "Unexpected source order or duplicate jobs")
    verify_table(base, plan, analysis, data)
    means = {p: prior.stats([j for s in plan["seeds"] for j in data[30, p, s]])["mean_jct_s"]
             for p in plan["policies"]}
    return plan, ids, means


def check_sources(dev, test, stream, recheck, pressure):
    """The two continuous variants may only change the submission clock of their own source windows."""
    prior.check_sources(dev, recheck, pressure)
    fresh = [job for seed in sorted(test) for job in test[seed]]
    seen = {job for rows in (dev, recheck) for block in rows.values() for job in block}
    require(len(fresh) == len(set(fresh)) and seen.isdisjoint(fresh), "Repeated or previously used test jobs")
    require(len(stream) == 1 and next(iter(stream.values())) == fresh, "Unexpected stream source or order")
    sources = dict(dev=dev, test=test, stream=stream, recheck=recheck, pressure=pressure)
    return {name: sum(map(len, entries.values())) for name, entries in sources.items()}


def verify(base=matrix.BASE, arena=matrix.ARENA):
    results = {s: verify_stage(base if s == "test" else base/s, arena, s) for s in COUNTS}
    counts = check_sources(**{s: ids for s, (_, ids, _) in results.items()})
    means = results["dev"][2]
    winner = min(matrix.ARMS, key=means.get)
    chosen = matrix.selection(base/"dev")
    require(chosen["winner"] == winner and chosen["means"] == {p: means[p] for p in matrix.ARMS},
            "Selection differs from development jobs")
    for stage, (plan, _, _) in results.items():
        if stage == "dev":
            continue
        require(plan["selection"] == chosen and plan["primary"]["policy"] == winner,
                f"{stage}: changed selected policy")
    print("Verified cells", COUNTS, "selected", winner)
    print("Source job counts", counts)
    print("Stream reuses test jobs. Pressure reuses recheck jobs. Neither adds an independent sample.")
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    parser.add_argument("--arena", type=Path, default=matrix.ARENA)
    args = parser.parse_args()
    verify(args.base.resolve(), args.arena.resolve())
