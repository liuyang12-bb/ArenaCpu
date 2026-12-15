"""Retain all paired labels while reporting the guard and fixed-cohort sensitivities."""
import argparse
from collections import defaultdict
import csv
from math import ceil, isclose
from statistics import fmean

from task2_8_prepare import digest, read_json
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_5_audit import ARCHIVE, BASE, NEW, dirname, grid


def movement(a, b, ids):
    # Contribution uses all jobs of the seed as denominator, so groups can add up.
    total = sum(x["jct_s"] for x in b.values())
    saved = [b[k]["jct_s"]-a[k]["jct_s"] for k in ids]
    queue = sum(b[k]["queue_s"]-a[k]["queue_s"] for k in ids)
    return dict(jobs=len(ids), faster=sum(s > 0 for s in saved), slower=sum(s < 0 for s in saved),
                harmed_over_10pct=sum(a[k]["jct_s"] > 1.10*b[k]["jct_s"] for k in ids),
                jct_contribution_s=sum(saved)/len(b), queue_contribution_s=queue/len(b),
                run_contribution_s=(sum(saved)-queue)/len(b), contribution_pp=100*sum(saved)/total,
                avg_saved_s=fmean(saved) if ids else None)


def cohorts(b):
    n = ceil(.05*len(b))
    longest = set(sorted(b, key=lambda k: (-b[k]["jct_s"], k))[:n])
    waiting = {j for j in b if b[j]["queue_s"] > 0}
    return dict(all=set(b), longest=longest, rest=b.keys()-longest, waited=waiting, no_wait=b.keys()-waiting,
                small={k for k in b if b[k]["requested_gpus"] <= 4},
                large={k for k in b if b[k]["requested_gpus"] > 4})


def tails(out, stage, audit):
    sources = {r["run"]: r for r in audit["runs"]}
    for cpu in grid(stage)[0]:
        for seed in grid(stage)[1]:
            def load(name):
                root = out if name in NEW else ARCHIVE/stage
                path = root/"runs"/dirname(cpu, seed, name)
                require(sources[path.name]["artifact_sha256"]["jobs.json"] == digest(path/"jobs.json"),
                        "Stale job report")
                return load_run(path)

            b = load("recover")
            groups = cohorts(b.jobs)
            for name in NEW:
                a = load(name)
                check_pair(a, b)
                effects = {k: movement(a.jobs, b.jobs, ids) for k, ids in groups.items()}
                for x, y in (("longest", "rest"), ("waited", "no_wait"), ("small", "large")):
                    for metric in ("jct_contribution_s", "queue_contribution_s", "contribution_pp", "jobs"):
                        require(isclose(effects[x][metric]+effects[y][metric], effects["all"][metric], abs_tol=1e-7),
                                "Cohort totals disagree")
                new_long = cohorts(a.jobs)["longest"]
                for label, record in effects.items():
                    yield dict(cpu=cpu, seed=seed, policy=name, control="recover", group=label,
                               in_new_longest=len(groups[label] & new_long), **record)


def sensitivity(pairs):
    data = defaultdict(list)
    for r in pairs:
        if r["scope"] == "all" and r["control"] in ("recover", "joint_retry", "share", "fixed_ram"):
            data[r["cpu"], r["policy"], r["control"]].append(r)
    for (cpu, name, control), group in sorted(data.items()):
        for label, rows in (("all", group), ("no_swap", [r for r in group if r["guarded"] == "False"]),
                            ("no_rejection", [r for r in group if r["extra_rejection"] == "False"]),
                            ("neither", [r for r in group if r["extra_rejection"] == r["guarded"] == "False"])):
            info = dict(cpu=cpu, policy=name, control=control, subset=label, pairs=len(rows),
                        seeds="|".join(r["seed"] for r in rows))
            for k in ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_reduction_s",
                      "max_queue_reduction_s", "share_slower_over_10pct"):
                info[k] = fmean(float(r[k]) for r in rows) if rows else None
            yield info


def leave_one_out(pairs):
    """Delete each label in turn. The full-sample result is always primary."""
    groups = defaultdict(list)
    for r in pairs:
        if r["scope"] == "all" and r["control"] == "recover":
            groups[r["cpu"], r["policy"]].append(r)
    for (cpu, name), rows in sorted(groups.items()):
        require(len(rows) == len({r["seed"] for r in rows}) == 5, "Need five matched seeds")
        for row in rows:
            others = [x for x in rows if x["seed"] != row["seed"]]
            info = dict(cpu=cpu, policy=name, control="recover", omitted=row["seed"])
            for k in ("mean_jct_gain_pct", "p95_jct_gain_pct", "mean_queue_reduction_s",
                      "mean_queue_s", "control_mean_queue_s", "share_slower_over_10pct"):
                info[k] = fmean(float(x[k]) for x in others)
            yield info


def main(stage):
    out = BASE / stage
    audit = read_json(out/"audit.json")
    require(audit["complete_matrix"], "Full audited matrix required")
    with (out/"pairs.csv").open(encoding="utf8") as f:
        pairs = list(csv.DictReader(f))
    rows = list(tails(out, stage, audit))
    write_csv(out/"fixed_by_seed.csv", rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["cpu"], row["policy"], row["group"]].append(row)
    fields = ("jobs", "faster", "slower", "harmed_over_10pct", "in_new_longest")
    mean_fields = ("jct_contribution_s", "queue_contribution_s", "run_contribution_s", "contribution_pp")
    result = [dict(cpu=cpu, policy=name, control="recover", group=group, seeds=len(batch),
                   **{k: sum(r[k] for r in batch) for k in fields},
                   **{k: fmean(r[k] for r in batch) for k in mean_fields})
              for (cpu, name, group), batch in sorted(grouped.items())]
    write_csv(out/"fixed_groups.csv", result)
    write_csv(out/"sensitivity.csv", list(sensitivity(pairs)))
    if stage == "main":
        write_csv(out/"leave_one_out.csv", list(leave_one_out(pairs)))
    print("Checked", len(rows), "control-defined cohort records")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("dev", "main"), required=True)
    main(p.parse_args().stage)
