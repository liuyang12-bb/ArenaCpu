"""Account for all observed job outcomes. Do not infer an individual counterfactual."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean, median

from task2_8_prepare import read_json, write_json
from task3_1_audit import require
from task3_3_load import write_csv

PAIRS = (("admit", "joint_retry"), ("recover", "joint_retry"), ("combined", "joint_retry"),
         ("combined", "admit"), ("combined", "recover"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def partition(rows, control):
    if int(rows["vetoes"]):
        return "veto"
    if int(rows["admissions"]) or int(control["admissions"]):
        return "retry_either"
    return "other"


def account(group, a, b, rows):
    require(a.keys() == b.keys(), "Unmatched jobs")
    parts = defaultdict(list)
    for job in sorted(a):
        x, y = a[job], b[job]
        record = dict(job=job)
        for k in ("jct_s", "queue_s", "run_s", "charge_s"):
            record[k] = float(y[k]) - float(x[k])
        require(record["jct_s"] == record["queue_s"] + record["run_s"], "Bad decomposition")
        parts[partition(x, y)].append(record)
        parts["all"].append(record)
    for sub in ("all", "veto", "retry_either", "other"):
        records = parts[sub]
        data = dict(**group, cohort=sub, observations=len(records), unique_jobs=len({r["job"] for r in records}))
        for field in ("jct_s", "queue_s", "run_s", "charge_s"):
            saving = sum(r[field] for r in records)
            data["total_saved_" + field] = saving
            data["contribution_" + field] = saving / len(a)
        data.update(faster=sum(r["jct_s"] > 0 for r in records), slower=sum(r["jct_s"] < 0 for r in records),
                    less_wait_later=sum(r["queue_s"] > 0 > r["jct_s"] for r in records),
                    more_wait_sooner=sum(r["queue_s"] < 0 < r["jct_s"] for r in records))
        rows.append(data)


def fixed_groups(cpu, by):
    """Use a common control to identify jobs, never an intervention outcome."""
    ref = by[cpu, "joint_retry"]
    groups = defaultdict(list)
    for uid, r in ref.items():
        if int(r["admissions"]):
            groups["control_retry"].append(uid)
            groups["control_reached" if r["speed_recovery_s"] else "control_never"].append(uid)
        else:
            groups["control_other"].append(uid)
    for cohort, ids in sorted(groups.items()):
        for name in ("joint_retry", "admit", "recover", "combined"):
            data = by[cpu, name]
            same = [data[k] for k in ids]
            row = dict(cpu=cpu, cohort=cohort, policy=name, observations=len(ids),
                       unique_jobs=len({j for s, j in ids}),
                       admissions=sum(int(r["admissions"]) > 0 for r in same),
                       vetoes=sum(int(r["vetoes"]) for r in same),
                       reached_after_admission=sum(bool(r["speed_recovery_s"]) for r in same))
            for metric in ("jct_s", "queue_s", "run_s"):
                changes = [float(ref[k][metric]) - float(data[k][metric]) for k in ids]
                row["mean_" + metric] = fmean(float(r[metric]) for r in same)
                row["mean_saved_" + metric] = fmean(changes)
                row["contribution_" + metric] = sum(changes) / len(ref)
                if metric == "jct_s":
                    row.update(faster=sum(v > 0 for v in changes), slower=sum(v < 0 for v in changes),
                               median_saved_jct_s=median(changes))
            yield row


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        if r["policy"] in ("retry_only", "joint_retry", "admit", "recover", "combined"):
            by[r["cpu"], r["policy"]].append(r)
    output = []
    for (cpu, name), jobs in sorted(by.items()):
        direct = [r for r in jobs if int(r["admissions"])]
        out = dict(cpu=cpu, policy=name, seeds=len({r["seed"] for r in jobs}), jobs=len(jobs),
                   admitted=len(direct), admitted_ids=len({r["job"] for r in direct}),
                   vetoed=sum(int(r["vetoes"]) for r in jobs))
        for label, key in (("card", "cards_recovery_s"), ("speed", "speed_recovery_s"),
                           ("opportunity", "first_target_speed_option_s"),
                           ("any_gain", "first_speedup_option_s"), ("selected", "first_selected_target_speed_option_s"),
                           ("veto_start", "veto_to_first_start_s")):
            delays = [float(r[key]) for r in jobs if r[key]]
            out[label + "_count"] = len(delays)
            out[label + "_median_s"] = median(delays) if delays else None
            out[label + "_mean_s"] = fmean(delays) if delays else None
        lost = [r for r in direct if not r["speed_recovery_s"]]
        out.update(never=len(lost), no_target_option=sum(not r["first_target_speed_option_s"] for r in lost),
                   no_speed_option=sum(not r["first_speedup_option_s"] for r in lost),
                   recovered_without_target_option=sum(bool(r["speed_recovery_s"]) and
                       (not r["first_target_speed_option_s"] or
                        float(r["first_target_speed_option_s"]) > float(r["speed_recovery_s"])) for r in direct))
        output.append(out)
    return output


def calibration(rows):
    # Observations are conditional on the chosen path. Veto can lead to another
    # smaller plan on restart. Its first start is not necessarily a full-width start.
    out = []
    by = defaultdict(list)
    for row in rows:
        if row["first_offer_wait_s"]:
            path = "accept" if row["first_offer_accepted"] == "True" else "veto"
            by[row["cpu"], row["policy"], path].append(row)
    for (cpu, name, path), cohort in sorted(by.items()):
        delays, predicted, errors, restored = [], [], [], []
        for r in cohort:
            estimate = float(r["first_offer_" + ("shrink" if path == "accept" else "wait") + "_finish_s"])
            errors.append(estimate - 300 * (int(r["completion_round"]) - int(r["first_offer_round"])))
            if path == "veto":
                predicted.append(float(r["first_offer_wait_s"]))
                delays.append(float(r["veto_to_first_start_s"]))
            elif r["speed_recovery_s"]:
                predicted.append(float(r["first_offer_restore_s"]))
                delays.append(float(r["speed_recovery_s"]))
                restored.append(float(r["first_offer_restore_s"]) >= float(r["speed_recovery_s"]))
        out.append(dict(cpu=cpu, policy=name, action=path, observations=len(cohort),
                        started_or_recovered=len(delays),
                        restart_retry_after_veto=sum(int(r["restarts"]) > 0 for r in cohort) if path == "veto" else None,
                        median_predicted_delay_s=median(predicted) if predicted else None,
                        median_observed_delay_s=median(delays) if delays else None,
                        recovered_by_estimate=sum(restored) if path == "accept" else None,
                        mean_finish_error_s=fmean(errors), median_finish_error_s=median(errors),
                        median_abs_finish_error_s=median(map(abs, errors))))
    return out


def analyze(folder, freeze):
    rows = read(folder / "episodes.csv")
    audit = read_json(folder / "audit.json")
    analysis = read_json(folder / "analysis.json")
    require(audit["complete_groups"] and not analysis["mixed_versions"] and len(rows) == audit["jobs"],
            "Inconsistent group, version or job count")
    for field in ("task34_sha256", "intervention_sha256"):
        require(analysis["versions"][field] == [freeze[field]], "Code version differs from freeze")
    groups = defaultdict(dict)
    for r in rows:
        key = (r["cpu"], r["policy"])
        uid = (r["seed"], r["job"])
        require(uid not in groups[key], "Duplicate observation")
        groups[key][uid] = r
    decomposition = []
    for cpu in sorted({r["cpu"] for r in rows}):
        for name, base in PAIRS:
            account(dict(cpu=cpu, policy=name, control=base), groups[cpu, name], groups[cpu, base], decomposition)
    write_csv(folder / "decomposition.csv", decomposition)
    write_csv(folder / "fixed_cohorts.csv", [row for cpu in sorted({r["cpu"] for r in rows})
                                              for row in fixed_groups(cpu, groups)])
    write_csv(folder / "recovery.csv", summarize(rows))
    write_csv(folder / "forecast.csv", calibration(rows))
    write_json(folder / "effects.json", dict(
        jobs=len(rows), versions_verified=True,
        fixed="Subgroups fixed by Joint-Retry under each label. Control reached and never are "
              "subsets of control_retry. Counts of jobs reaching target require a retry in that arm.",
        decomposition="Partitions are veto by policy, other retry in either policy, then all others. "
                      "Contributions divide by all observations. Positive seconds saved favor policy.",
        forecast="First valid forecast only. Estimate minus observed. Compare only executed paths. "
                 "For accepted jobs, delays conditional on speed recovery. After a veto, measure "
                 "first start regardless of size. Never treat these as counterfactual effects.",
        opportunity="First scored upgrade crossing the rate target under shared prediction. Actual "
                    "execution can cross without that option via host allocations, other moves or resumes."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    analyze(args.out, read_json(args.freeze or args.out.parent / "dev/freeze.json"))
