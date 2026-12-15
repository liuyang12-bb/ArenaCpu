"""Audit Task 3.5 candidate rankings on the exact states encountered by each policy."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from itertools import groupby, zip_longest
from math import isclose, isfinite
from pathlib import Path

try:
    from orjson import loads
except ImportError:
    from json import loads

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_2_audit import ARENA, SPEC
from task3_2_validate import code
from task3_3_audit import ORACLE, load_rates
from task3_3_load import write_csv
from task3_4_decisions import verify

BASE = ROOT / "results/task3_5"
WINDOWS = {"dev": (0, 1440), "main": (2000, 3716)}
COLUMN = dict(reference=0, preview=1, protect=2, cpu_first=0, combined=3, fixed_ram=3)
CPU = ("cpu_first", "combined", "fixed_ram")
EPS = 1e-8
COUNTS = """
trials arrival upgrade arrival_candidates upgrade_candidates preview_arrival_changes
preview_upgrade_changes preview_score_differences selected_vs_shared_upgrade
selected_vs_shared_arrival protection_changes cpu_dominated cpu_steps filtered
filtered_steps cpu_changes cpu_replacements cpu_stops skipped_candidate_cards
cpu_jobs skipped_jobs option option_steps bonus_options protected_bonus applied_options
applied_s protected_s selected_options selected_bonus selected_applied
peer_loss_options selected_peer_loss_s pending_options filtered_options
recovery_changes
""".split()
FILES = ("trials.jsonl.gz", "decisions.jsonl.gz", "events.jsonl.gz", "policy.json", "telemetry.json",
         "jobs.json", "metrics.json", "run.json", "admissions.jsonl")


def same(a, b):
    return (a is b if a is None or b is None else
            isfinite(a) and isfinite(b) and isclose(a, b, abs_tol=EPS, rel_tol=1e-11))


def pick(rows, candidates, col, excluded=()):
    """Match Arena's stable tie break on positive original GPU gain."""
    return max((i for i, scores in enumerate(rows) if scores[col] is not None and i not in excluded),
               key=lambda i: (rows[i][col], candidates[i][1]), default=None)


def verify_plan(plan, rec, host, nodes, rates):
    """Recompute rates using the logged allocation, not the evaluator's cache."""
    alloc, gpu = plan["nodes"], plan["gpu"]
    require(alloc and len({n for n, *_ in alloc}) == len(alloc), "Repeated or empty plan node")
    width, count = alloc[0][1], len(alloc)
    upper = []
    for n, w, cpu, ram in alloc:
        kind, cap = nodes[n]
        require(kind == gpu and w == width and 0 < w <= cap and
                0 < cpu <= cap * host.cpu + EPS and 0 < ram <= cap * host.ram + EPS,
                "Impossible trial allocation")
        upper.append((n, w, cap * host.cpu, ram))
    key = f"{count}_{gpu}_{count}_n_{width}_d"
    rate = rates[rec["model_key"]][key][0]
    supply = host.limit(rec, alloc)
    expected = dict(gpu_rate=rate, host_rate=supply, rate=min(rate, supply), cards=width * count,
                    cpu_only_ceiling=min(rate, host.limit(rec, upper)), tune_s=min(10 * width * count, 40))
    for k, val in expected.items():
        verify(plan[k], val, k)


def check_cpu(item, candidate, row):
    before, after = item["before"], item["after"]
    require(item["job"] == candidate[0] and after["cards"] > before["cards"],
            "CPU filter on wrong job or non-expansion")
    require(min(item["shared_rate"], item["same_ram_rate"]) > 0 and
            before["rate"] > max(item["shared_rate"], item["same_ram_rate"]) + EPS and
            item["net_s"] <= EPS and item["own_s"] <= EPS, "Invalid CPU alternative")
    verify(row[1], item["net_s"], "preview CPU substitution score")


def check_cpu_references(item, rec, host, nodes):
    # Trial files omit occupancy. Check that at least one legal sharing ratio
    # yields both rates at once. The executing contracts are checked elsewhere.
    before = item["before"]
    require(len(before["nodes"]) == 1, "CPU reallocation on a distributed job")
    node, width, _, ram = before["nodes"][0]
    capacity = nodes[node][1]
    for used in range(width + 1, capacity + 1):
        cores, shared_ram = host.node_share(capacity, used, width)
        def rate(memory):
            return min(before["gpu_rate"], host.limit(rec, [(node, width, cores, memory)]))
        if same(item["shared_rate"], rate(shared_ram)) and same(item["same_ram_rate"], rate(ram)):
            return
    raise ValueError("Inconsistent CPU-only and shared rates")


def check_option(event, row, col, excluded, chosen, stats):
    """Verify the logged active model, including filtered candidates omitted from the final ranking."""
    before, after = event["before"], event["after"]
    target, credit, own, net = (event[k] for k in ("target_rate", "credit_s", "own_s", "net_s"))
    loss, pending = event["peer_loss_s"], event["pending"]
    require(all(map(isfinite, (credit, own, net, loss, target))) and credit >= 0 and target > 0 and
            pending >= 0 and loss >= 0 and net + loss + EPS >= own, "Invalid recovery state")
    require(not pending or after["cards"] <= before["cards"], "Expanded with waiting jobs")
    require(event["selected"] == chosen and event["filtered"] == excluded, "Option selection mismatch")
    faster = after["rate"] > before["rate"] + EPS
    bonus = max(0., min(credit, own, net)) if faster and before["rate"] < target - EPS else 0.
    require(isfinite(event["projected_s"]) and event["projected_s"] >= 0 and
            isfinite(event["tail_s"]) and event["tail_s"] > 0, "Invalid projected time")
    factor = (0. if pending or loss > EPS else min(1., event["projected_s"] / event["tail_s"]))
    require(0 <= factor <= 1, "Invalid protection factor")
    applied = bonus * factor if col >= 2 else bonus
    verify(event["bonus_s"], bonus, "recovery bonus")
    verify(event["factor"], factor, "protection factor")
    verify(event["applied_s"], applied, "applied bonus")
    verify(row[col % 2], net + bonus, "unprotected score")
    verify(row[col % 2 + 2], net + bonus * factor, "protected score")
    stats.update(dict(option=1, bonus_options=bonus > 0,
                      protected_bonus=col >= 2 and bonus > 0 and factor < 1, applied_options=applied > 0,
                      protected_s=bonus - applied, applied_s=applied, selected_options=chosen,
                      selected_bonus=chosen and bonus > 0, selected_applied=chosen and applied > 0,
                      peer_loss_options=loss > EPS, selected_peer_loss_s=loss if chosen else 0,
                      pending_options=pending > 0, filtered_options=excluded))


def check_trial(t, d, policy, stats, options=()):
    """Reconstruct upgrade winners with and without each scoring intervention."""
    require(t and d and all(t[k] == d[k] for k in ("kind", "round", "selected")),
            "Unpaired trial or decision")
    kind, chosen, rows = t["kind"], t["selected"], t["rows"]
    require(kind in ("arrival", "upgrade") and rows and
            all(len(x) == 4 and all(v is None or isfinite(v) for v in x) for x in rows), "Bad score rows")
    col = COLUMN[policy]
    stats.update({"trials": 1, kind: 1, kind + "_candidates": len(rows),
                  "preview_" + kind + "_changes": t["shared_pick"] != t["preview_pick"],
                  "selected_vs_shared_" + kind: chosen != t["shared_pick"],
                  "preview_score_differences": sum(not same(r[0], r[1]) for r in rows)})
    if kind == "arrival":
        require(not options and not t["cpu"] and len(rows) == len(d["scores"]) and
                all(same(x[0], x[2]) and same(x[1], x[3]) and same(x[col], y)
                    for x, y in zip(rows, d["scores"])), "Arrival score mismatch")
        job = d["job"] if chosen is not None and rows[chosen][col] is not None else None
        require(t["job"] == job and t["unprotected_pick"] == t["unfiltered_pick"] == chosen ==
                t["preview_pick" if col % 2 else "shared_pick"] and
                all(0 <= t[k] < len(rows) for k in ("shared_pick", "preview_pick")), "Arrival selection mismatch")
        return
    candidates = d["candidates"]
    require(len(rows) == len(candidates) and d["arena"] ==
            max(range(len(candidates)), key=lambda i: candidates[i][1]), "Original GPU winner mismatch")
    cpu = {item["index"]: item for item in t["cpu"]}
    require(len(cpu) == len(t["cpu"]) and all(0 <= i < len(rows) for i in cpu), "Duplicate or bad CPU index")
    for i, item in cpu.items():
        check_cpu(item, candidates[i], rows[i])
    excluded = cpu if policy in CPU else {}
    for i, (row, (_, _, score)) in enumerate(zip(rows, candidates)):
        require(same(None if i in excluded else row[col], score), "Final candidate score differs")
    picks = dict(shared_pick=pick(rows, candidates, 0), preview_pick=pick(rows, candidates, 1),
                 unprotected_pick=pick(rows, candidates, col % 2, excluded),
                 unfiltered_pick=pick(rows, candidates, col),
                 selected=pick(rows, candidates, col, excluded))
    require(all(t[k] == value for k, value in picks.items()), "Incorrect upgrade ranking")
    require(t["job"] == (candidates[chosen][0] if chosen is not None else None), "Wrong selected job")
    old = picks["unfiltered_pick"]
    changed = old != chosen
    removed = 0
    if changed:
        require(old in excluded, "Changed winner without a CPU exclusion")
        removed = cpu[old]["after"]["cards"] - cpu[old]["before"]["cards"]
    stats.update(dict(cpu_dominated=len(cpu), cpu_steps=bool(cpu), filtered=len(excluded),
                      filtered_steps=bool(excluded), cpu_changes=changed,
                      cpu_stops=changed and chosen is None, cpu_replacements=changed and chosen is not None,
                      skipped_candidate_cards=removed, protection_changes=chosen != picks["unprotected_pick"],
                      option_steps=bool(options)))
    if options:
        scores = {i: row[col] for i, row in enumerate(rows) if row[col] is not None and i not in excluded}
        scores.update((i, e["net_s"]) for i, e in options if i not in excluded)
        plain = max(scores, key=lambda i: (scores[i], candidates[i][1]), default=None)
        stats["recovery_changes"] += int(plain != chosen)
    for i, e in options:
        require(e["job"] == candidates[i][0] and e["round"] == d["round"], "Wrong tracked option")
        require(e["previous"] == (i == plain) and e["final_pick"] == t["job"] and
                e["original_pick"] == (candidates[plain][0] if plain is not None else None),
                "Incorrect unweighted recovery winner")
        check_option(e, rows[i], col, i in excluded, i == chosen, stats)
        if i == chosen:
            require([v[:2] for v in e["after"]["nodes"]] == d["nodes"], "Selected placement mismatch")


def reconcile(trials, decisions, policy, options, admitted, stats):
    """Match steps in sequence. Steps with no feasible GPU candidate have no decision row."""
    groups = iter(groupby(options, key=lambda e: e["step"]))
    previous, last = 0, -1
    cpu_jobs, skipped = set(), set()
    for t, d in zip_longest(trials, decisions):
        require(t and d and last <= d["round"], "Incorrect order or missing paired trial")
        last = d["round"]
        paired = []
        if d["kind"] == "upgrade":
            active = [i for i, (job, _, _) in enumerate(d["candidates"])
                      if job in admitted and admitted[job] <= last and t["rows"][i][COLUMN[policy]] is not None]
            if active:
                step, events = next(groups, (None, []))
                require(step is not None and step > previous, "Missing tracked candidate step")
                previous = step
                events = list(events)
                require(len(events) == len(active), "Unexpected tracked candidate count")
                paired = list(zip(active, events))
        check_trial(t, d, policy, stats, paired)
        cpu_jobs.update(item["job"] for item in t["cpu"])
        if t["selected"] != t["unfiltered_pick"]:
            skipped.add(d["candidates"][t["unfiltered_pick"]][0])
    require(next(groups, None) is None, "Unmatched tracked option")
    stats.update(cpu_jobs=len(cpu_jobs), skipped_jobs=len(skipped))


def inspect(path, stage, nodes, rates):
    run = load_run(path)
    m = run.manifest
    name = m["policy"]
    require(name in COLUMN and WINDOWS[stage] == (m["skip_rounds"], m["rounds"]),
            "Unexpected policy or submission window")
    counts = read_json(path / "telemetry.json")["counts"]
    previous = read_json(path / "policy.json")
    stats, admitted = Counter(), {}
    host = HostModel(read_json(CATALOG), "share", m["cpu"], m["ram"], m["input_map"])
    with (path / "admissions.jsonl").open(encoding="utf8") as stream:
        for e in map(loads, stream):
            admitted.setdefault(e["job"], e["round"])

    def options(stream):
        for e in map(loads, stream):
            if e["kind"] != "option":
                continue
            rec = run.jobs[e["job"]]
            for key in ("before", "after"):
                verify_plan(e[key], rec, host, nodes, rates)
            target = min(rec["input_iter"] * rec["batch"] / rec["reference_seconds"],
                         rec["k_samples_per_s"] * host.fraction(rec["template"], host.cpu, host.ram))
            verify(e["target_rate"], target, "target throughput")
            verify(e["projected_s"], (e["round"] - rec["arrive_round"]) * 300 +
                   e["remaining_iterations"] * rec["batch"] / target, "projected time")
            yield e

    def trials(stream):
        for t in map(loads, stream):
            for item in t["cpu"]:
                rec = run.jobs[item["job"]]
                for key in ("before", "after"):
                    verify_plan(item[key], rec, host, nodes, rates)
                check_cpu_references(item, rec, host, nodes)
            yield t

    with gzip.open(path / "trials.jsonl.gz", "rb") as trial, gzip.open(path / "decisions.jsonl.gz", "rb") as d, \
            gzip.open(path / "events.jsonl.gz", "rb") as events:
        reconcile(trials(trial), map(loads, d), name, options(events), admitted, stats)
    for k in ("trials", "upgrade", "arrival", "cpu_dominated", "filtered", "option", "protected_bonus"):
        require(counts.get(k, 0) == stats[k], f"Telemetry mismatch {k}")
    for k, orig in (("arrival", "arrival_multiple"), ("upgrade", "upgrade_with_options"),
                    ("upgrade_candidates", "upgrade_candidates")):
        require(stats[k] == previous.get(orig, 0), f"Controller counter mismatch {k}")
    require(stats["recovery_changes"] == previous["intervention"].get("changed_steps", 0),
            "Recovery change count mismatch")
    require(not stats.keys() - set(COUNTS), "Unknown trial counter")
    result = dict(run=run.name, cpu=m["cpu"], seed=m["seed"], policy=name, **{k: stats[k] for k in COUNTS})
    return result, {file: digest(path / file) for file in FILES}


def audit(stage, out, workers=1, arena=ARENA, oracle=ORACLE, reference=False):
    out = out or BASE / stage
    meta, rates = load_rates(arena, oracle)
    nodes = topology(arena / SPEC)
    paths = sorted(p for p in (out / ("reference" if reference else "runs")).iterdir() if p.is_dir())
    require(workers >= 1 and paths, "Expected positive workers and completed runs")
    check = partial(inspect, stage=stage, nodes=nodes, rates=rates)
    if workers == 1:
        pairs = list(map(check, paths))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(check, paths))
    grouped, rows, hashes = defaultdict(list), [], {}
    for row, sha in pairs:
        require((row["policy"] == "reference") == reference, "Wrong reference selection")
        rows.append(row)
        hashes[row["run"]] = sha
        grouped[row["cpu"], row["policy"]].append(row)
    summary = []
    for (cpu, policy), batch in sorted(grouped.items()):
        seeds = sorted(x["seed"] for x in batch)
        require(len(set(seeds)) == len(batch), "Duplicate seed")
        summary.append(dict(cpu=cpu, policy=policy, runs=len(batch), seeds="|".join(map(str, seeds)),
                            **{k: sum(x[k] for x in batch) for k in COUNTS}))
    if reference:
        out = out / "reference_trials"
        out.mkdir(exist_ok=True)
    write_csv(out / "trials.csv", rows)
    write_csv(out / "summary_trials.csv", summary)
    report = dict(stage=stage, cells=len(rows), groups=summary, runs=rows, artifact_sha256=hashes,
                  auditor_sha256=code("task3_5_trials"), gpu_rates_sha256=meta["gpu_rates_sha256"],
                  scope="Only new replays. Counts sum over seeds, candidate evaluations and upgrade steps. "
                        "Arrival picks are checked for consistency, not independently re-ranked without peer deltas.",
                  method="Reconstructs policy-specific upgrade rankings and single-factor winners on the "
                         "same state. Checks tracked bonuses, placement rates and CPU filter predicates. "
                         "Cross-checks CPU rates for a possible common occupancy. Candidate net progress, "
                         "credits and projected tail cutoffs are inputs.",
                  limitations="Skipped candidate cards count proposed incremental GPUs only when CPU filtering "
                              "changes a winner. These are not actual GPU-hours or final allocations. "
                              "Repeated steps and alternative winners may use the same cards.")
    write_json(out / "trials_audit.json", report)
    print(f"Verified {len(rows)} runs, {sum(x['trials'] for x in rows)} paired decisions")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=WINDOWS, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--oracle", type=Path, default=ORACLE)
    audit(**vars(p.parse_args()))
