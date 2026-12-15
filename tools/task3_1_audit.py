"""Verify drained execution ledgers, source fingerprints and historical controls."""
import argparse
from collections import Counter, defaultdict
import gzip
from functools import lru_cache
import json
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_profiles import CATALOG
from task2_9_simulate import OFFICIAL_DB, advance
from task3_0_parity import compare
from task3_1_analysis import load_run
from task3_1_matrix import matrix
from task3_1_run import BASE


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@lru_cache(maxsize=32)
def fingerprint(path):
    return digest(path)


def check_sources(path, run, arena):
    m = run.manifest
    sources = {"catalog": CATALOG, "arena_db": arena / OFFICIAL_DB,
               "topology": arena / "resources/sim_cluster_spec.json",
               "trace": arena / "traces/simulate_trace_philly.csv"}
    code = {"fast": "task3_0_fast", "fast_extra": "task3_0_fast_extra",
            "guard": "task3_0_guarded", "launcher": "task3_1_run",
            "executor": "task2_9_simulate"}
    if m["policy"] not in ("prop", "share"):
        code["policy"] = "task3_1_policy"
    if m["policy"] in ("host_rank", "gpu_rank"):
        code["diagnostic"] = "task3_1_rank"
    if m["policy"] == "gpu_rank":
        code["gpu_rank"] = "task3_1_gpu_rank"
    for k, name in code.items():
        sources[k] = ROOT / "tools" / (name + ".py")
    for key, file in sources.items():
        require(fingerprint(file) == m[key + "_sha256"], f"{run.name}: changed {key}")
    swaps = read_json(path / "swap_events.json")
    require(len(swaps) == run.guards and all(s["unchanged"] and s["line"] == 835 for s in swaps),
            f"{run.name}: swap exception mismatch")
    require(not run.metrics["gpu_runtime_modules"], f"{run.name}: unexpected runtime")


def audit_rows(run, rows):
    """Independently accumulate execution, waiting, migration and simulated work by job."""
    n = run.manifest["rounds"]
    running, pending, changed, evidence = Counter(), Counter(), Counter(), Counter()
    remaining = {j: float(x["input_iter"]) for j, x in run.jobs.items()}
    arrivals = {j: x["arrive_round"] for j, x in run.jobs.items()}
    end = {j: (x["completion_time_s"] - run.origin) / 300 for j, x in run.jobs.items()}
    full, used, queued, queue_peak = Counter(), Counter(), Counter(), Counter()
    count = 0
    for i, row in enumerate(rows):
        count += 1
        require(row["round"] == i and row["interval_start_s"] == run.origin + 300 * i, "Non-sequential clock")
        wait, active = row["pending"], row["running"]
        scope = "drain" if i >= n else ("busy" if i >= 960 else "early" if i < 240 else "middle")
        seen = set(wait)
        require(len(seen) == len(wait), "Duplicate pending job")
        for j in wait:
            require(arrivals[j] <= i < end[j], "Queue outside job lifetime")
            pending[j] += 1
        queued[scope] += len(wait)
        queue_peak[scope] = max(queue_peak[scope], len(wait))
        cards = 0
        for x in active:
            j = x["job"]
            require(j not in seen and arrivals[j] <= i < end[j], "Duplicate or invalid active job")
            seen.add(j)
            require(remaining[j] == x["remaining_iterations"] > 0, "Nonconserved work")
            rate = x["effective_samples_per_s"]
            require(0 < rate <= x["gpu_samples_per_s"], "Invalid effective rate")
            width = sum(node[1] for node in x["nodes"])
            cards += width
            evidence[x["evidence"]] += width
            running[j] += 1
            changed[j] += x["changed"]
            cost = min(10 * width, 40) if x["changed"] else 0
            remaining[j] = advance(remaining[j], rate / run.jobs[j]["batch"], 300, cost)[0]
            require((remaining[j] == 0) == (end[j] == i + 1), "Unexpected completion interval")
        require(cards <= 1280, "Invalid cluster capacity")
        used[scope] += cards
        full[scope] += cards == 1280
    require(count == run.metrics["rounds"] and not active and not wait, "Incomplete drain")
    require(evidence == run.metrics["gpu_rounds_by_lookup"], "Mismatched GPU evidence")
    for j, item in run.jobs.items():
        require(remaining[j] == 0 and pending[j] * 300 == item["queue_s"]
                and (running[j] + pending[j]) * 300 == item["jct_s"]
                and changed[j] == item["changes"], f"Inconsistent job ledger: {j}")
    return dict(rounds=count, jobs=len(run.jobs), active_job_rounds=sum(running.values()),
                queued_job_rounds=sum(pending.values()), changes=sum(changed.values()),
                cards_by_lookup=dict(evidence), gpu_rounds=dict(used), full_rounds=dict(full),
                peak_queue=dict(queue_peak), queue_job_rounds_by_phase=dict(queued))


def audit_decisions(path, run):
    stages = defaultdict(Counter)
    policy = run.manifest["policy"]
    with gzip.open(path / "decisions.jsonl.gz", "rb") as stream:
        for d in map(json.loads, stream):
            i = d["round"]
            c = stages["drain" if i >= run.manifest["rounds"] else ("busy" if i >= 960 else "earlier")]
            chosen = d["selected"]
            if d["kind"] == "arrival":
                c["arrival_multiple"] += 1
                c["arrival_changed"] += chosen != d["arena"]
                if chosen != d["arena"]:
                    require(d["scores"][chosen] > d["scores"][d["arena"]], "Invalid arrival re-ranking")
                continue
            require(d["kind"] == "upgrade", "Invalid event type")
            options = d["candidates"]
            c["upgrade_with_options"] += 1
            c["upgrade_candidates"] += len(options)
            c["upgrade_stopped"] += chosen is None
            c["upgrade_changed_target"] += chosen is not None and chosen != d["arena"]
            allowed = [k for k, (_, _, score) in enumerate(options)
                       if score is not None and (policy in ("idle", "host_rank", "gpu_rank") or score > 1e-8)]
            expected = max(allowed, key=lambda k: (options[k][2], options[k][1]), default=None)
            require(chosen == expected, "Unexpected upgrade choice")
            require(d["arena"] == max(range(len(options)), key=lambda k: options[k][1]), "Invalid reference")
    totals = sum(stages.values(), Counter())
    stats = read_json(path / "policy.json")
    for field in ("arrival_multiple", "arrival_changed", "upgrade_with_options",
                  "upgrade_stopped", "upgrade_changed_target", "upgrade_candidates"):
        require(totals[field] == stats.get(field, 0), "Decision counts differ")
    return dict(stages)


def check_prop_serialization(previous, path, report):
    """The historical launcher parsed --cpu as float, this one as int."""
    if (not report["complete_logs"] or report["input_difference"] is not None
            or not report["jobs_equal"] or not report["metrics_equal"]):
        raise ValueError("Not a representation-only difference")
    count = 0
    with gzip.open(previous / "rounds.jsonl.gz", "rb") as before, gzip.open(path / "rounds.jsonl.gz", "rb") as now:
        for i, (x, y) in enumerate(zip(before, now, strict=True)):
            a, b = json.loads(x), json.loads(y)
            require(a == b and b["round"] == i, "Different Prop state")
            for item in b["running"]:
                for node in item["nodes"]:
                    node[2] = float(node[2])
            require(json.dumps(b, separators=(",", ":")).encode() == x.rstrip(b"\r\n"),
                    "Unexpected difference outside Prop CPU serialization")
            count += 1
    require(count == report["compared_rounds"], "Unexpected comparison length")
    report.update(cpu_as_float_equal_rounds=count, values_passed=True)


def audit(path, arena, out):
    run = load_run(path)
    m = run.manifest
    check_sources(path, run, arena)
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        ledger = audit_rows(run, map(json.loads, stream))
    decisions = audit_decisions(path, run)
    result = dict(run=run.name, **ledger, swap_exceptions=run.guards,
                  stderr_bytes=(path / "stderr.log").stat().st_size, decisions=decisions,
                  sources_match=True)
    c, s, p = m["cpu"], m["seed"], m["policy"]
    previous = None
    if m["rounds"] == 240 and p in ("share", "prop"):
        previous = ROOT / f"results/task2_9/runs/c{c}_mix50_s{s}_{p}"
    elif m["rounds"] == 1440 and p == "share":
        previous = ROOT / f"results/task3_0/runs/c{c}_s{s}"
    if previous:
        report = compare(previous, path, prefix=1440 if m["rounds"] == 1440 else None)
        if p == "prop" and not report["passed"]:
            check_prop_serialization(previous, path, report)
        else:
            report["values_passed"] = report["passed"]
        write_json(out / "validation" / (run.name + ".json"), report)
        require(report["values_passed"], "Historical replay mismatch")
        result["matched_rounds"] = report["compared_rounds"]
    write_json(out / "audit" / (run.name + ".json"), result)
    print(path.name, ledger["rounds"], "rounds verified", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=BASE / "runs")
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--cells", nargs="+")
    args = p.parse_args()
    names = args.cells or [c[0] for c in matrix()]
    rows = [audit(args.runs / name, args.arena, args.out) for name in names]
    if not args.cells:
        write_json(args.out / "audit.json", dict(expected=len(names), runs=rows,
                   jobs=sum(x["jobs"] for x in rows), rounds=sum(x["rounds"] for x in rows),
                   matched_rounds=sum(x.get("matched_rounds", 0) for x in rows)))


if __name__ == "__main__":
    main()
