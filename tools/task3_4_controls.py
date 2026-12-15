"""Compare audited Task 3.3 controls with replays using the final-state guard."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_analysis import check_pair, load_run, measure
from task3_1_audit import require
from task3_3_load import write_csv
from task3_3_run import POLICIES
from task3_4_effects import read


def outcomes(root, records, name):
    path = root / "runs" / name
    for file in ("jobs.json", "run.json", "metrics.json"):
        require(digest(path / file) == records[name]["artifact_sha256"][file], "Stale control audit")
    return load_run(path)


def compare(previous, current, name):
    check_pair(current, previous)
    a, b = current.jobs, previous.jobs
    ma, mb = measure(a.values()), measure(b.values())
    m = current.manifest
    require(m["policy"] == previous.manifest["policy"], "Unequal control policies")
    return dict(run=name, cpu=m["cpu"], seed=m["seed"], policy=m["policy"], jobs=len(a),
                invalid_candidates=m["invalid_candidates"], swap_exceptions=current.guards,
                changed_records=sum(x != b[j] for j, x in a.items()),
                changed_jct=sum(x["jct_s"] != b[j]["jct_s"] for j, x in a.items()),
                changed_queue=sum(x["queue_s"] != b[j]["queue_s"] for j, x in a.items()),
                **{"new_minus_old_" + k: ma[k] - mb[k] for k in ("mean_jct_s", "p95_jct_s", "mean_queue_s")})


def sensitivity(pairs):
    groups = defaultdict(list)
    for row in pairs:
        if row["scope"] == "all" and row["control"] in ("share", "joint_retry"):
            groups[row["cpu"], row["policy"], row["control"]].append(row)
    output = []
    for (cpu, policy, control), group in sorted(groups.items()):
        for subset in ("all", "no_swap_exception", "no_extra_rejection", "neither"):
            selected = [r for r in group if (
                (subset not in ("no_swap_exception", "neither") or r["guarded"] == "False") and
                (subset not in ("no_extra_rejection", "neither") or not r["extra"]))]
            result = dict(cpu=cpu, policy=policy, control=control, subset=subset,
                          pairs=len(selected), seeds="|".join(r["seed"] for r in selected))
            for field in ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_reduction_s"):
                result[field] = fmean(float(r[field]) for r in selected) if selected else None
            output.append(result)
    return output


def main(folder, previous):
    old, new = ({r["run"]: r for r in read_json(a / "audit.json")["runs"]} for a in (previous, folder))
    experiment = read_json(folder.parent / "dev/freeze.json")
    expected = {f"philly_c{c}_s{s}_{p}" for c in (experiment["primary_cpu"], experiment["sensitivity_cpu"])
                for s in experiment["seeds"] for p in experiment["policies"]}
    require(set(new) == expected, "Missing frozen cells or unexpected workload")
    rows = []
    rejects = {}
    for name, row in sorted(new.items()):
        rejects[str(row["cpu"]), str(row["seed"]), row["policy"]] = row["invalid_candidates"]
        require(row["skip_rounds"] == experiment["window"][0] and
                row["submission_rounds"] == experiment["window"][1] - experiment["window"][0],
                "Different study window")
        if row["policy"] in POLICIES:
            rows.append(compare(outcomes(previous, old, name), outcomes(folder, new, name), name))
    pairs = read(folder / "pairs.csv")
    for row in pairs:
        row["extra"] = any(rejects[row["cpu"], row["seed"], row[k]] for k in ("policy", "control"))
    write_csv(folder / "controls.csv", rows)
    write_csv(folder / "sensitivity.csv", sensitivity(pairs))
    summary = dict(runs=len(rows), jobs=sum(r["jobs"] for r in rows),
                   changed_runs=sum(r["changed_records"] > 0 for r in rows),
                   runs_with_rejections=sum(r["invalid_candidates"] > 0 for r in rows),
                   changed_without_rejections=[r["run"] for r in rows if r["changed_records"] and
                                               not r["invalid_candidates"]],
                   **{k: sum(r[k] for r in rows) for k in ("changed_records", "changed_jct", "changed_queue")})
    write_json(folder / "controls.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/task3_4/main")
    parser.add_argument("--previous", type=Path, default=ROOT / "results/task3_3")
    args = parser.parse_args()
    main(args.out, args.previous)
