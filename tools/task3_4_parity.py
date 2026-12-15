"""Verify the two controls with and without logging and freeze the intervention files."""
import argparse
import gzip
import hashlib
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_4_run import BASE, POLICIES


def contents(file):
    hasher = hashlib.sha256()
    with gzip.open(file, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def compare(path, baseline):
    a, b = load_run(path), load_run(baseline)
    check_pair(a, b)
    require(a.manifest["policy"] == b.manifest["policy"], "Different control")
    require(a.manifest["final_state_sha256"] == b.manifest["final_state_sha256"]
            and b.manifest["shadow"] and not a.manifest["shadow"], "Wrong shadow configuration")
    changed = [j for j in a.jobs if a.jobs[j] != b.jobs[j]]
    require(not changed, f"Unexpected job outcomes for {changed[:3]}")
    files = {}
    for filename in ("rounds.jsonl.gz", "decisions.jsonl.gz", "admissions.jsonl", "rejections.json"):
        sha = contents if filename.endswith(".gz") else digest
        files[filename] = sha(path / filename)
        require(files[filename] == sha(baseline / filename), f"Unexpected change in {filename}")
    return dict(name=path.name, jobs=len(a.jobs), changed_jobs=len(changed),
                rounds=a.metrics["rounds"], uncompressed_sha256=files)


def freeze(dev):
    versions = dict(task34_sha256=digest(ROOT / "tools/task3_4_run.py"),
                    intervention_sha256=digest(ROOT / "tools/task3_4_policy.py"))
    pairs = [compare(dev / "runs" / p.name, p) for p in sorted((dev / "shadow").iterdir()) if p.is_dir()]
    require({p["name"].split("_", 3)[-1] for p in pairs} == {"joint_retry", "retry_only"},
            "Need both shadow controls")
    group = {}
    for p in sorted((dev / "runs").iterdir()):
        if not p.is_dir():
            continue
        run = load_run(p)
        m = run.manifest
        require(all(m[k] == v for k, v in versions.items()) and not m["shadow"], "Changed version")
        require(m["skip_rounds"] == 0 and m["rounds"] == 1440 and m["seed"] == 2901
                and m["cpu"] == 6 and len(run.jobs) == 794, "Unexpected development workload")
        group[m["policy"]] = digest(p / "jobs.json")
    require(set(group) == set(POLICIES), "Incomplete development group")
    audit = read_json(dev / "audit.json")
    require(not audit["budget_violations"] and not audit["rate_mismatches"], "Invalid ledger")
    return dict(**versions, development=group, parity=pairs, primary="joint_retry",
                window=[2000, 5716], primary_cpu=6, sensitivity_cpu=3, ram_gb_per_gpu=62.5,
                seeds=list(range(3301, 3306)), policies=sorted(group))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, default=BASE / "dev")
    args = p.parse_args()
    result = freeze(args.dev)
    write_json(args.dev / "freeze.json", result)
    print("Matched", sum(x["jobs"] for x in result["parity"]), "control job records",
          result["intervention_sha256"])
