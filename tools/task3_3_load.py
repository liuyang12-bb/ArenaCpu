"""Relate observed congestion and allocator activity to paired outcomes."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

from task2_8_prepare import read_json
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_1_decompose import decompose
from task3_3_matrix import BASE, dirname, matrix


def sum_submission(values):
    return sum(v for k, v in values.items() if k != "drain")


def capture(path, audit, run):
    m = run.manifest
    require(audit["run"] == run.name and audit["jobs"] == len(run.jobs), "Audit and run disagree")
    require(audit["submission_rounds"] == m["rounds"], "Window differs")
    s = audit["scopes"]
    phases = [x for k, x in s.items() if k not in ("all", "drain")]
    shared = sum(x["multi_job_node_rounds"] for x in phases)
    occupied = sum(x["node_rounds"] for x in phases)
    require(sum(x["rounds"] for x in phases) == m["rounds"], "Incomplete submission window")
    d = read_json(path / "policy.json")
    actions = d.get("retry", {})
    return dict(run=run.name, trace_type=m["trace_type"], cpu=m["cpu"], seed=m["seed"], policy=m["policy"],
                jobs=len(run.jobs), submission_rounds=m["rounds"],
                assigned_gpu_pct=100 * sum_submission(audit["gpu_rounds"]) / (1280 * m["rounds"]),
                full_rounds=sum_submission(audit["full_rounds"]),
                peak_waiting=max(audit["peak_queue"].values()),
                queued_job_rounds=audit["queued_job_rounds"],
                waiting_before_cutoff_s=300 * sum_submission(audit["queue_job_rounds_by_phase"]) / len(run.jobs),
                occupied_node_rounds=occupied, shared_node_rounds=shared,
                shared_node_pct=100 * shared / occupied, protected=d.get("protection", {}).get("protected_trials", 0),
                retries=actions.get("attempts", 0),
                accepted=actions.get("accepted_arrivals", 0) + actions.get("accepted_restarts", 0),
                **{key: s["all"][key] for key in ("cpu_changed_job_rounds", "ram_changed_job_rounds",
                                                  "ram_gain_job_rounds", "faster_job_rounds", "slower_job_rounds")})


def compare_jobs(a, b):
    check_pair(a, b)
    changed = [j for j in a.jobs if a.jobs[j]["jct_s"] != b.jobs[j]["jct_s"]]
    different_waits = [j for j in a.jobs if a.jobs[j]["queue_s"] != b.jobs[j]["queue_s"]]
    split = decompose(a, b)
    return dict(trace_type=a.manifest["trace_type"], cpu=a.manifest["cpu"], seed=a.manifest["seed"],
                policy=a.manifest["policy"], control=b.manifest["policy"], jobs=len(a.jobs),
                jct_changed_jobs=len(changed), queue_changed_jobs=len(different_waits),
                same_all_job_records=a.jobs == b.jobs, guarded=bool(a.guards or b.guards),
                **{k: split[k] for k in ("submission_reduction_s", "drain_reduction_s",
                                         "trimmed_count", "trimmed_mean_jct_gain_pct", "largest_harm_job",
                                         "largest_harm_s", "largest_benefit_job", "largest_benefit_s")})


def write_csv(out, rows):
    with out.open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE)
    parser.add_argument("--pressure", action="store_true", help="Only the separate 4x Helios runs")
    args = parser.parse_args()
    out = args.out / "pressure" if args.pressure else args.out
    audit = read_json(out / "audit.json")
    require(audit.get("supplemental", False) == args.pressure, "Unexpected primary or pressure directory")
    audits = {a["run"]: a for a in audit["runs"]}
    planned = [c for c in matrix() if not args.pressure or c.trace == "helios"]
    require(set(audits) == {dirname(c) for c in planned}, "Missing or extra audited runs")
    records, comparisons = [], []
    groups = defaultdict(dict)
    for c in planned:
        p = out / "runs" / dirname(c)
        r = load_run(p)
        records.append(capture(p, audits[r.name], r))
        groups[c.trace, c.cpu, c.seed][c.policy] = r
    for group in groups.values():
        for control in ("share", "host_rank", "retry_only"):
            comparisons.append(compare_jobs(group["joint_retry"], group[control]))
        comparisons.append(compare_jobs(group["retry_only"], group["host_rank"]))
    write_csv(out / "pressure.csv", records)
    write_csv(out / "sensitivity.csv", comparisons)
    print(len(records), "runs", len(comparisons), "comparisons")


if __name__ == "__main__":
    main()
