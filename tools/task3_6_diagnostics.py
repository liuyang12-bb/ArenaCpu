"""Cross-check aggregate JCT directly against paired jobs and audited resource ledgers."""
import argparse
from collections import Counter, defaultdict
import csv
from math import ceil, isclose
from pathlib import Path
from statistics import fmean

from task2_8_prepare import digest, read_json
from task3_1_analysis import INPUTS, check_pair, load_run, signature
from task3_1_audit import require
from task3_3_load import write_csv
import task3_6_matrix as matrix


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def components(pairs):
    """Partition the change in mean JCT with a single baseline denominator."""
    sums = Counter()
    for new, ref in pairs:
        for prefix, job in (("new_", new), ("ref_", ref)):
            wait, jct = job["queue_s"], job["jct_s"]
            first = job["start_time_s"] + jct - job["completion_time_s"]
            require(0 <= first <= wait < jct, "Invalid wait")
            sums.update({prefix+"jct": jct, prefix+"wait": wait, prefix+"initial": first,
                         prefix+"resume": wait-first, prefix+"active": jct-wait})
    total = sums["ref_jct"]
    change = {k+"_pp": 100 * (sums["ref_"+k]-sums["new_"+k]) / total
              for k in ("jct", "wait", "initial", "resume", "active")}
    require(isclose(change["initial_pp"] + change["resume_pp"] + change["active_pp"],
                    change["jct_pp"], abs_tol=1e-9), "JCT decomposition failed")
    return dict(jobs=len(pairs), **change, control_wait_share_pct=100*sums["ref_wait"]/total,
                mean_jct_s=sums["new_jct"]/len(pairs), mean_queue_s=sums["new_wait"]/len(pairs),
                p95_jct_s=p95([j["jct_s"] for j, _ in pairs]), p95_queue_s=p95([j["queue_s"] for j, _ in pairs]),
                max_queue_s=max(j["queue_s"] for j, _ in pairs),
                faster=sum(j["jct_s"] < r["jct_s"] for j, r in pairs),
                slower_over_10pct=sum(j["jct_s"]*10 > r["jct_s"]*11 for j, r in pairs),
                queue_worse=sum(j["queue_s"] > r["queue_s"] for j, r in pairs),
                waited=sum(j["queue_s"] > 0 for j, r in pairs),
                less_wait_but_slower=sum(j["queue_s"] < r["queue_s"] and j["jct_s"] > r["jct_s"]
                                         for j, r in pairs))


def resource_rates(rows):
    """Use actual GPU-round exposure, never the average of per-window percentages."""
    n = sum(r["submission_rounds"] for r in rows)
    def submission(key):
        return sum(v for r in rows for phase, v in r[key].items() if phase != "drain")
    def count(key):
        return sum(r["scopes"]["all"][key] for r in rows)
    baseline = count("normalized_equal_rate")
    work = count("normalized_rate")
    occupied = sum(r["scopes"]["all"]["node_rounds"] - r["scopes"]["drain"]["node_rounds"] for r in rows)
    shared = sum(r["scopes"]["all"]["multi_job_node_rounds"] -
                 r["scopes"]["drain"]["multi_job_node_rounds"] for r in rows)
    return dict(submission_rounds=n, submission_assigned_pct=100*submission("gpu_rounds")/(n*matrix.CAPACITY),
                submission_full_pct=100*submission("full_rounds")/n,
                submission_multi_job_pct=100*shared/occupied,
                peak_queued=max(max(r["peak_queue"].values(), default=0) for r in rows),
                assigned_gpu_hours=count("gpu_rounds")/12,
                normalized_rate_gain_pct=100*(work-baseline)/baseline,
                ram_delta_pp=100*count("normalized_ram_delta")/baseline,
                cpu_changed_pct=100*count("cpu_changed_job_rounds")/count("job_rounds"),
                ram_changed_pct=100*count("ram_changed_job_rounds")/count("job_rounds"),
                fallback_card_time_pct=100*sum(r["cards_by_lookup"].get("native_fallback", 0)
                                               for r in rows)/count("gpu_rounds"),
                invalid_candidates=sum(r["invalid_candidates"] for r in rows))


def diagnostics(base):
    report = read_json(base / "audit.json")
    meta = read_json(base / "analysis.json")
    require(report["cells"] == meta["runs"] == len(matrix.CELLS) and report["complete_matrix"]
            and not report["rate_mismatches"] and not report["budget_violations"]
            and report["freeze_sha256"] == digest(base / "freeze.json") == meta["freeze_sha256"],
            "Incomplete audit or different protocol")
    ledger = {r["run"]: r for r in report["runs"]}
    with (base/"summary.csv").open(encoding="utf-8", newline="") as f:
        headline = {(r["scenario"], int(r["cpu"]), r["policy"]): r for r in csv.DictReader(f)
                    if r["scope"] == "all" and r["control"] == "share"}
    collected, times, budgets = defaultdict(list), defaultdict(list), defaultdict(list)
    controls, across = {}, {}
    for cell in matrix.CELLS:
        path = matrix.folder(base, cell)
        run = load_run(path)
        label = (cell.scenario, cell.cpu, cell.policy)
        same = tuple(k for k in INPUTS if k != "arrive_round")
        block = [signature(run.jobs[j], same) for j in sorted(run.jobs)]
        require(across.setdefault(cell.seed, block) == block, "Work or host labels changed across loads")
        control = controls.setdefault(cell[:3], run)
        require(control.manifest["policy"] == "share", "Wrong control")
        check_pair(run, control)
        row = ledger[path.name]
        for name in ("jobs.json", "schedule.json", "run.json", "metrics.json"):
            require(row["artifact_sha256"][name] == digest(path / name), "Raw data changed since audit")
        collected[label].extend((job, control.jobs[k]) for k, job in run.jobs.items())
        times[label].extend(read_json(path / "schedule.json")["durations_s"])
        budgets[label].append(row)
    summary, by_family = [], []
    for key, pairs in collected.items():
        labels = dict(zip(("scenario", "cpu", "policy"), key))
        record = components(pairs)
        if key[-1] != "share":
            expected = headline[key]
            for k in ("mean_jct_s", "mean_queue_s", "p95_jct_s", "max_queue_s",
                      "p95_queue_s", "jobs", "slower_over_10pct", "jct_pp"):
                field = "mean_jct_gain_pct" if k == "jct_pp" else k
                require(isclose(float(expected[field]), record[k], abs_tol=1e-8), f"Mismatch at {key}: {field}")
        summary.append(dict(**labels, **record, **resource_rates(budgets[key]),
                            schedule_p95_ms=1000*p95(times[key]), schedule_mean_ms=1000*fmean(times[key])))
        denom = sum(r["jct_s"] for _, r in pairs)
        for family in sorted(set(r["family"] for _, r in pairs)):
            sub = [(j, r) for j, r in pairs if r["family"] == family]
            weight = sum(r["jct_s"] for _, r in sub) / denom
            metrics = components(sub)
            by_family.append(dict(**labels, family=family, **metrics, baseline_jct_weight_pct=100*weight,
                                  contribution_pp=metrics["jct_pp"]*weight))
    write_csv(base/"diagnostics.csv", summary)
    write_csv(base/"families.csv", by_family)
    print("Cross-checked", len(summary), "policy groups against raw jobs and audit.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=matrix.BASE)
    diagnostics(p.parse_args().base)
