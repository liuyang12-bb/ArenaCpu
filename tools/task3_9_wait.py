"""Recover initial and post-start waiting directly from Task 3.9 interval ledgers."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from math import isclose
from pathlib import Path
from statistics import fmean

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import INPUTS, load_run, signature
from task3_1_audit import require
from task3_4_audit import loads
from task3_9_analysis import percentile
import task3_9_matrix as matrix


TIMES = ("initial_wait_s", "resume_wait_s", "queue_s", "run_s", "jct_s")


def recover(run, rows):
    initial, later, active = Counter(), Counter(), Counter()
    n = 0
    for i, r in enumerate(rows):
        t = run.origin + 300*i
        require(r["round"] == i and r["interval_start_s"] == t, "Clock mismatch")
        pending, running = r["pending"], [x["job"] for x in r["running"]]
        alive = {j for j, item in run.jobs.items()
                 if item["arrive_round"] <= i and t < item["completion_time_s"]}
        require(len(alive) == len(pending)+len(running) and alive == set(pending).union(running),
                "Missing, duplicate or out-of-lifetime job")
        for uid in pending:
            wait = later if active[uid] else initial
            wait[uid] += 300
        for uid in running:
            if not active[uid]:
                require(t == run.jobs[uid]["start_time_s"], "Incorrect first start")
            active[uid] += 300
        n += 1
    require(n == run.metrics["rounds"], "Truncated history")
    for uid, item in run.jobs.items():
        require(active[uid] > 0 and initial[uid]+later[uid] == item["queue_s"]
                and item["queue_s"]+active[uid] == item["jct_s"], f"{uid}: inconsistent waiting or JCT")
        item.update(initial_wait_s=initial[uid], resume_wait_s=later[uid], run_s=active[uid])
    return run.jobs


def levels(jobs):
    result = {"mean_"+k: fmean(j[k] for j in jobs) for k in TIMES}
    for k in TIMES[:3]:
        times = [j[k] for j in jobs]
        result["p95_"+k] = percentile(times, 95)
        result["max_"+k] = max(times)
    return result


def compare(new, share):
    require(new.keys() == share.keys() and len(new), "Mismatched job sets")
    keys = sorted(new)
    require(all(signature(new[k], INPUTS) == signature(share[k], INPUTS) for k in keys), "Unpaired inputs")
    delta = {k: new[k]["jct_s"]-share[k]["jct_s"] for k in keys}
    ratios = {k: Fraction(new[k]["jct_s"])/Fraction(share[k]["jct_s"]) for k in keys}

    def case(key):
        a, b = new[key], share[key]
        return dict(seed=key[0], job=key[1], family=a["family"], requested_gpus=a["requested_gpus"],
                    template=a["template"], jct_ratio=float(ratios[key]),
                    policy={k: a[k] for k in TIMES}, share={k: b[k] for k in TIMES},
                    delta={k: a[k]-b[k] for k in TIMES})

    return dict(jobs=len(new), levels=levels(list(new.values())), share=levels(list(share.values())),
                faster=sum(d < 0 for d in delta.values()), equal=sum(d == 0 for d in delta.values()),
                slower=sum(d > 0 for d in delta.values()), worst_ratio=case(max(keys, key=ratios.get)),
                worst_delta=case(max(keys, key=delta.get)))


def analyze(base):
    main, audit = (read_json(base/name) for name in ("analysis.json", "audit.json"))
    require(main["audit_sha256"] == digest(base/"audit.json") and audit["complete_matrix"]
            and main["freeze_sha256"] == audit["freeze_sha256"] == digest(base/"freeze.json")
            and main["seeds"] == read_json(base/"freeze.json")["seeds"], "Stale analysis or audit")
    groups = defaultdict(dict)
    cells = matrix.cells(main["seeds"])
    require(len(cells) == main["runs"] == len(audit["files"]), "Incomplete matrix")
    for cell in cells:
        path = matrix.folder(base, cell)
        for name in ("jobs.json", "metrics.json", "run.json", "rounds.jsonl.gz"):
            require(digest(path/name) == audit["files"][path.name][name], f"Changed artifact {path.name}/{name}")
        run = load_run(path)
        require(signature(run.manifest, cell._fields) == tuple(cell), "Unexpected run")
        with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
            jobs = recover(run, map(loads, stream))
        groups[cell.mix, cell.policy].update({(cell.seed, j): r for j, r in jobs.items()})
    comparisons = [dict(mix=mix, policy=p, control="share", **compare(groups[mix, p], groups[mix, "share"]))
                   for mix in matrix.MIXES for p in matrix.POLICIES if p != "share"]
    ref = main["primary"]
    primary, = [r for r in comparisons if (r["mix"], r["policy"]) == (ref["mix"], ref["policy"])]
    for k in ("jobs", "faster", "equal", "slower"):
        require(primary[k] == ref[k], f"Primary {k} mismatch")
    for label, prefix in (("levels", ""), ("share", "control_")):
        for k in ("mean_initial_wait_s", "mean_resume_wait_s", "mean_queue_s", "p95_queue_s",
                  "max_queue_s", "mean_jct_s"):
            require(isclose(primary[label][k], ref[prefix+k], abs_tol=1e-8), f"Primary {prefix+k} mismatch")
    result = dict(sample=main["sample"], runs=len(cells), checked_jobs=sum(map(len, groups.values())),
                  analysis_sha256=digest(base/"analysis.json"), source_sha256=digest(Path(__file__)),
                  definition="Pool jobs through drain including zero waits. Nearest-rank P95. "
                             "Run time includes charged placement intervals. Delta is policy minus Share. "
                             "Maxima break ties by earliest seed then job alias.",
                  primary=primary, comparisons=comparisons)
    write_json(base/"wait.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=matrix.BASE)
    result = analyze(p.parse_args().base)
    print("Checked", result["checked_jobs"], "job histories in", result["runs"], "runs")
