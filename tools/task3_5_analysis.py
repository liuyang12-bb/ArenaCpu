"""Pair Task 3.5 interventions with the exact Philly controls from Task 3.4."""
from collections import defaultdict

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import INPUTS, SOURCES, check_pair, load_run, signature
from task3_1_audit import require
from task3_2_validate import code
from task3_3_analysis import KEY, compare, describe, execution_stats
from task3_3_load import write_csv
from task3_3_scenarios import cohorts
from task3_4_analysis import overhead, summarize
from task3_5_audit import (CONTROLS, NEW, POLICIES, ARENA, primary, archived_rows, arguments,
                           check_groups, check_manifest, parser, paths_for, payload, reuse)

COMPARISONS = (tuple((p, "share") for p in POLICIES if p != "share")
               + tuple((p, "joint_retry") for p in ("recover", *NEW))
               + tuple((p, "recover") for p in NEW)
               + tuple(("combined", p) for p in NEW if p != "combined"))


def audited_rows(out, archive, chosen):
    report = read_json(out / "audit.json")
    require(report["selection"] == chosen.describe(), "Run the execution audit on this exact selection first")
    require(report["archived_audit_sha256"] == digest(archive / "audit.json") and
            report["archived_decisions_sha256"] == digest(archive / "decision_audit.json"),
            "Archived audit changed since verification")
    rows = {r["run"]: r for r in report["runs"]}
    require(len(rows) == len(report["runs"]) == report["cells"] and not report["rate_mismatches"]
            and not report["budget_violations"], "Invalid audit results")
    return rows


def load_runs(chosen, out, archive, unaudited=False):
    paths = paths_for(out, archive, chosen)
    meta, _ = primary.load_rates(ARENA, primary.ORACLE)
    controls, decisions = archived_rows(archive, meta)
    if not unaudited:
        ledgers = audited_rows(out, archive, chosen)
        require(ledgers.keys() == paths.keys(), "Audit coverage mismatch")
    runs = []
    for name, path in paths.items():
        run = load_run(path)
        check_manifest(run, meta)
        m = run.manifest
        policy = m["policy"]
        files = payload(path, policy)
        if policy in CONTROLS:
            reuse(run, controls[name], decisions[name], files, meta)
        if not unaudited:
            row = ledgers[name]
            require(row["artifact_sha256"] == files and row["policy"] == policy
                    and row["rounds"] == run.metrics["rounds"] and row["jobs"] == len(run.jobs),
                    f"{name}: simulation artifacts differ from the audit")
            if policy in NEW:
                require(row["source"] == "task3_5" and row["auditor_sha256"] == code("task3_5_audit"),
                        f"{name}: stale execution audit")
            else:
                require(row["source"] == "task3_4", f"{name}: control provenance changed")
        rejected = read_json(path / "rejections.json")
        require(isinstance(rejected, list) and len(rejected) == m["invalid_candidates"],
                f"{name}: wrong final-state guard count")
        info = read_json(path / "policy.json")
        for key in ("retry", "allocation", "protection"):
            run.metrics[key] = info.get(key, {})
        runs.append(run)
    return runs


def validate(runs, chosen):
    check_groups(runs, chosen)
    groups, versions = defaultdict(dict), defaultdict(set)
    pins = fixed = None
    labels = {}
    inputs = tuple(k for k in INPUTS if k != "template")
    for run in runs:
        m = run.manifest
        require(m["trace_type"] == "philly" and m["execution_policy"] == "share", "Different execution model")
        sources = {k: m[k] for k in SOURCES + ("rounds", "skip_rounds", "trace_filename", "final_state_sha256")}
        sources["origin_s"] = run.origin
        require(pins is None or pins == sources, "Different simulator sources, window or clock")
        pins = sources
        for name, value in m.items():
            if name.endswith("_sha256") and name not in sources and value is not None:
                versions[name].add(value)
        key, p = signature(m, KEY), m["policy"]
        group = groups[key]
        if group:
            check_pair(run, next(iter(group.values())))
        else:
            jobs = {j: signature(r, inputs) for j, r in run.jobs.items()}
            require(fixed is None or fixed == jobs, "Different trace inputs across budgets or seeds")
            fixed = jobs
            label = {j: r["template"] for j, r in run.jobs.items()}
            require(labels.setdefault(m["seed"], label) == label, "Label assignments changed across CPU budgets")
        group[p] = run
    mixed = sorted(k for k, v in versions.items() if len(v) != 1)
    require(not mixed, f"Different code versions in the same experiment: {mixed}")
    return groups, pins, {k: sorted(v) for k, v in versions.items()}


def scopes(jobs):
    """Task 3.3 groups based only on initial widths, arrival rounds and nominal service."""
    for (factor, label), ids in cohorts(jobs, cross=True).items():
        if factor in ("all", "requested_gpus", "gpu_group", "pressure", "request_pressure"):
            yield label, ids


def compare_group(group, ids, cutoff):
    slower = {"share": 0.}
    for policy, control in COMPARISONS:
        if policy not in group or control not in group:
            continue
        a, b = group[policy], group[control]
        d = compare(a, b, ids, cutoff)
        if control == "share":
            slower[policy] = d["share_slower_over_10pct"]
        x, y = (d[p + "mean_jct_s"] - d[p + "mean_queue_s"] for p in ("", "control_"))
        count = sum(a.jobs[j]["queue_s"] < b.jobs[j]["queue_s"]
                    and a.jobs[j]["jct_s"] > b.jobs[j]["jct_s"] for j in ids)
        d.update(policy=policy, control=control, guarded=bool(a.guards or b.guards),
                 mean_run_s=x, control_mean_run_s=y, mean_run_reduction_s=y - x,
                 run_speed_gain_pct=100 * (y / x - 1), queue_better_jct_worse=count,
                 vs_share_slower_over_10pct=slower[policy],
                 control_vs_share_slower_over_10pct=slower[control],
                 slower_reduction_vs_share_pp=slower[control] - slower[policy],
                 extra_rejection=bool(a.manifest["invalid_candidates"] or b.manifest["invalid_candidates"]))
        for field in ("faster", "equal", "slower", "queue_better_jct_worse"):
            d[field + "_pct"] = 100 * d[field] / len(ids)
        yield d


def analyze(runs, chosen):
    groups, pins, versions = validate(runs, chosen)
    rows, pairs = [], []
    for key, group in sorted(groups.items()):
        labels = dict(zip(KEY, key))
        ref = group["share"]
        cutoff = ref.origin + 300 * labels["rounds"]
        for p in chosen.policies:
            r = group[p]
            stats = execution_stats(r)
            stats.update(schedule_mean_wall_s=r.metrics.get(
                "schedule_mean_wall_s", stats["schedule_total_wall_s"] / stats["total_rounds"]),
                invalid_candidates=r.manifest["invalid_candidates"])
            rows.append(dict(**labels, policy=p, source="task3_4" if p in CONTROLS else "task3_5",
                             **stats, **describe(r, sorted(ref.jobs), cutoff)))
        for scope, ids in scopes(ref.jobs):
            pairs.extend(dict(**labels, scope=scope, **d) for d in compare_group(group, ids, cutoff))
    summary = list(summarize(pairs))
    require(all(r["pairs"] == len(chosen.seeds) for r in summary), "Missing paired observations")
    comparisons = [(p, c) for p, c in COMPARISONS if p in chosen.policies and c in chosen.policies]
    require(sum(r["scope"] == "all" for r in pairs) == len(comparisons) * len(groups), "Missing comparisons")
    audit = dict(runs=len(rows), groups=len(groups), selection=chosen.describe(),
                 pinned_sources=pins, versions=versions, mixed_versions=[],
                 comparisons=comparisons, analyzer_sha256=code("task3_5_analysis"),
                 pairing="One workload per window. Labels repeat across budgets, not independent arrival traces. "
                         "Equal weight per label seed. Nearest-rank P95. A positive gain means shorter times. "
                         "Task 3.3 paired bootstrap for at least five label seeds, conditional on this trace.",
                 scope="All jobs, initial GPU counts and bands, and Task 3.3 offered load before arrival. "
                       "High means >= 960 requested GPUs out of 1280 assuming immediate service at reference "
                       "speed. Counts aggregate repeated labels. Groups overlap.",
                 slowdown="share_slower_over_10pct compares to the current row's control. Fields containing "
                          "vs_share always use Arena-Share. The reduction is in percentage points.",
                 run="Run seconds include reconfiguration. Speed gain is a ratio for fixed work per nonwaiting "
                     "second. Missing percentages are undefined when a baseline is zero.",
                 overhead="Averages include quiet rounds, version-specific logging and execution. "
                          "Swap exceptions and final-state rejections are kept in the paired sample.")
    tables = dict(runs=rows, overhead=list(overhead(rows)), pairs=pairs, summary=summary)
    return tables, audit


def main():
    cli = parser(__doc__)
    cli.add_argument("--unaudited-preview", action="store_true",
                     help="Write provisional tables under preview_tables/ while the execution audit is running")
    args = cli.parse_args()
    chosen, out, archive = arguments(args)
    runs = load_runs(chosen, out, archive, args.unaudited_preview)
    tables, audit = analyze(runs, chosen)
    audit["execution_audit_sha256"] = None if args.unaudited_preview else digest(out / "audit.json")
    destination = out / "preview_tables" if args.unaudited_preview else out
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(destination / (name + ".csv"), rows)
    write_json(destination / "analysis.json", audit)
    print("Paired", audit["runs"], "replays in", audit["groups"], "groups at", destination)


if __name__ == "__main__":
    main()
