"""Post-hoc accounting by initial GPU request. Follow every actual placement through drain."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from math import isclose
from pathlib import Path

from task2_8_prepare import digest, read_json
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
import task3_6_matrix as matrix


def observed(path, audit):
    run = load_run(path)
    for name in ("jobs.json", "rounds.jsonl.gz"):
        require(digest(path/name) == audit["artifact_sha256"][name], "Changed job or round log")
    result = defaultdict(Counter)
    expanded = set()
    for key, job in run.jobs.items():
        width = job["requested_gpus"]
        result[width].update({"jobs": 1, job["family"]: 1, "jct": job["jct_s"], "wait": job["queue_s"],
                              "sensitive": int(job["template"] != "low_sensitivity")})
    with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
        for row in map(loads, stream):
            for j in row["running"]:
                job_id = j["job"]
                width = run.jobs[job_id]["requested_gpus"]
                part = result[width]
                cards = sum(n[1] for n in j["nodes"])
                part["gpu_rounds"] += cards
                part["active"] += 1
                part[j["gpu"]] += 1
                if cards > width:
                    expanded.add(job_id)
                    part["expanded"] += 1
                part["limited"] += j["effective_samples_per_s"] + 1e-9 < j["gpu_samples_per_s"]
    for key in expanded:
        result[run.jobs[key]["requested_gpus"]]["expanded_jobs"] += 1
    for part in result.values():
        require(part["active"]*300 == part["jct"]-part["wait"], "Width accounting mismatch")
    require(sum(v["gpu_rounds"] for v in result.values()) == audit["scopes"]["all"]["gpu_rounds"],
            "Missing card time")
    return result


def main(base):
    audit = read_json(base/"audit.json")
    require(audit["complete_matrix"] and audit["freeze_sha256"] == digest(base/"freeze.json"),
            "Missing full audit")
    verified = {r["run"]: r for r in audit["runs"]}
    groups = defaultdict(Counter)
    for cell in matrix.CELLS:
        path = matrix.folder(base, cell)
        for width, totals in observed(path, verified[path.name]).items():
            groups[cell.scenario, cell.cpu, cell.policy, width].update(totals)
    with (base/"summary.csv").open(encoding="utf8", newline="") as f:
        expected = {(r["scenario"], int(r["cpu"]), r["policy"], r["scope"]): float(r["mean_jct_gain_pct"])
                    for r in csv.DictReader(f) if r["control"] == "share"}
    records = []
    contributions = Counter()
    for (scenario, cpu, policy, width), totals in sorted(groups.items()):
        control = groups[scenario, cpu, "share", width]
        denom = sum(groups[scenario, cpu, "share", n]["jct"] for n in (1, 2, 4))
        weight = control["jct"]/denom
        gain = 100 * (control["jct"]-totals["jct"]) / control["jct"]
        key = (scenario, cpu, policy)
        require(isclose(gain, expected.get(key+(str(width),), 0), abs_tol=1e-9), "Width gain mismatch")
        contributions[key] += weight*gain
        record = dict(scenario=scenario, cpu=cpu, policy=policy, requested=width, jobs=totals["jobs"],
                      baseline_weight_pct=weight*100, gain_pct=gain, contribution_pp=weight*gain,
                      active_rounds=totals["active"], gpu_hours=totals["gpu_rounds"]/12,
                      mean_assigned_cards=totals["gpu_rounds"]/totals["active"])
        for k in ("bert", "moe", "wide_resnet", "sensitive", "expanded_jobs"):
            record[k+"_pct"] = 100*totals[k]/totals["jobs"]
        for k in ("a100", "v100", "a40", "a10", "expanded", "limited"):
            record[k+"_active_pct"] = 100*totals[k]/totals["active"]
        records.append(record)
    for key, total in contributions.items():
        require(isclose(total, expected.get(key+("all",), 0), abs_tol=1e-9), "JCT contributions do not add up")
    write_csv(base/"widths.csv", records)
    print("Verified width contributions for", len(records), "subgroups")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=matrix.BASE)
    main(p.parse_args().base)
