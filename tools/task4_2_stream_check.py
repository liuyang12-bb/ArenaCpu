"""Post-hoc Task 4.2 Balance and Priority check on the unchanged Task 4.0 continuous jobs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task3_1_audit import require
from task3_3_load import write_csv
import task4_0_matrix as original
import task4_2_matrix as m
import task4_2_priority_run as runner


ARCHIVE = original.BASE/"stream"
BASE = m.BASE/"stream_check"
SEEDS = tuple(range(4101, 4105))
ARMS = ("balance", "priority")
CONTROLS = ("share", "compact")
CELLS = tuple(m.Cell(30, 3, 6, s, p) for s in SEEDS for p in ARMS)
FILES = ("run.json", "metrics.json", "jobs.json", "rounds.jsonl.gz")
new_folder = m.folder


def source(base, cell):
    return original.source(ARCHIVE, cell)


def folder(base, cell):
    return original.folder(ARCHIVE, cell) if cell.policy in CONTROLS else new_folder(base, cell)


def design(arena):
    old = read_json(ARCHIVE/"freeze.json")
    audit = read_json(ARCHIVE/"audit.json")
    frozen = read_json(m.BASE/"priority"/"freeze.json")
    require(old["seeds"] == list(SEEDS) and old["jobs"] == 320 and old["mixes"] == [30]
            and audit["complete_matrix"] and not audit["budget_violations"] and not audit["rate_mismatches"]
            and audit["freeze_sha256"] == digest(ARCHIVE/"freeze.json"), "Wrong source or incomplete audit")
    fields = ("task37_sha256", "matrix37_sha256", "versions", "oracle", "official")
    require(all(old[k] == frozen[k] for k in fields) and frozen["parent"] == "balance"
            and all(digest(arena/k) == v for k, v in frozen["official"].items())
            and all(digest(Path(__file__).with_name(k+".py")) == v for k,v in frozen["modules"].items()),
            "Scheduler, execution or profile drift")
    controls = {}
    for seed in SEEDS:
        for p in CONTROLS:
            cell = m.Cell(30,3,6,seed,p)
            path = folder(BASE,cell)
            hashes = audit["files"][path.name]
            info = read_json(path/"run.json")
            require(all(digest(path/k)==hashes[k] for k in FILES)
                    and info["freeze_sha256"]==digest(path.parent.parent/"freeze.json")
                    and all(info[k]==v for k,v in cell._asdict().items()), "Control changed")
            controls[path.name] = hashes
        directory = source(BASE,cell)
        meta = old["inputs"][directory.name]
        require(meta == read_json(directory/"meta.json") and meta["source_seeds"] == [4001+2*(seed-4101),4002+2*(seed-4101)]
                and all(digest(directory/k)==meta[field+"_sha256"] for k,field in
                        ((m.hold.TRACE,"trace"), (m.hold.SPEC,"topology"), ("labels.json","labels"))),
                "Changed Task 4.0 stream")
    return dict(stage="stream_check", post_hoc=True, independent_sample=False, jobs=320, seeds=list(SEEDS),
                modules=frozen["modules"], inputs=old["inputs"], controls=controls, cells=len(CELLS),
                schedule=[c._asdict() for c in CELLS], archive_sha256=digest(ARCHIVE/"freeze.json"),
                archive_audit_sha256=digest(ARCHIVE/"audit.json"),
                priority_sha256=digest(m.BASE/"priority"/"freeze.json"),
                **{k:old[k] for k in fields})


def one(base, arena, i, sha):
    cell = CELLS[i]
    require(read_json(base/"freeze.json")["schedule"][i] == cell._asdict() and
            digest(base/"freeze.json") == sha and folder(base,cell).parent == base/"runs", "Unexpected worker")
    if cell.policy == "priority":
        # Keep the frozen adapter and worker, replacing only its historical input lookup.
        with patch.object(runner,"source",source):
            runner.one(base,arena,i,sha)
    else:
        from task4_2_run import execute
        require(all(digest(Path(__file__).with_name(k+".py"))==v
                    for k,v in read_json(base/"freeze.json")["modules"].items()),"Worker drift")
        with patch.object(m,"source",source):
            execute(base,arena,cell,sha)


def launch(base, arena, workers, resume):
    plan = design(arena)
    if not (base/"freeze.json").exists():
        require(not (base/"runs").exists(), "Unfrozen runs")
        write_json(base/"freeze.json",plan)
    require(plan == read_json(base/"freeze.json"),"Changed design")
    sha = digest(base/"freeze.json")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    todo = []
    for i, cell in enumerate(CELLS):
        path = folder(base,cell)
        if path.exists():
            require(resume and read_json(path/"complete.json")==dict(freeze_sha256=sha, run_sha256=digest(path/"run.json")),
                    "Partial output or missing --resume")
        else:
            todo.append(i)

    def worker(i):
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--base",str(base),"--arena",str(arena),
                        "--one",str(i),"--sha",sha],env=env,check=True)
        print("Completed",folder(base,CELLS[i]).name,flush=True)

    print("Frozen",sha,len(todo),"runs",flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(worker,todo))
    require(plan == design(arena), "Parent artifacts changed")


def inspect(cell, base, plan):
    import task4_2_priority_check as priority
    import task4_2_audit as audit
    require(cell in CELLS and plan["jobs"] == 320, "Wrong review target")
    if cell.policy == "priority":
        # Keep both exchange_totals and the independent pending-queue order reconstruction.
        with patch.multiple(priority, group=lambda _: "stream_check", stage=lambda *_: ARCHIVE,
                            source=source, folder0=folder):
            return priority.inspect(cell, base, plan)
    with patch.multiple(m, source=source, folder=folder):
        row, hashes = audit.inspect(cell, base, plan["jobs"], {}, {})
    return dict(stage="stream_check", **row), hashes


def summarize(samples):
    from task4_2_priority_check import summarize as paired
    summary, pairs, subsets = [], [], []
    for p in ARMS:
        for control in (*CONTROLS, "balance"):
            if p == control:
                continue
            label = dict(stage="stream_check", mix=30, policy=p, control=control)
            row, details = paired(label, samples[p], samples[control])
            summary.append(row)
            for r in details:
                r["source_group"] = "dev_source" if r["seed"] in SEEDS[:2] else "other_source"
                pairs.append(r)
            for group, seeds in (("dev_source", SEEDS[:2]), ("other_source", SEEDS[2:])):
                data = [{s:samples[arm][s] for s in seeds} for arm in (p, control)]
                sub, _ = paired(dict(**label, source_group=group), *data)
                subsets.append(sub)
    return summary, pairs, subsets


def review(base, arena, workers):
    import task4_2_audit as auditor
    from task4_2_diagnostics import actions
    plan = read_json(base/"freeze.json")
    require(design(arena) == plan, "Changed policy or archive")
    require(set((base/"runs").iterdir()) == {folder(base, c) for c in CELLS}, "Incomplete stream replay")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(partial(inspect, base=base, plan=plan), CELLS))
    rows = [row for row, _ in results]
    pins = {r["run"]:files for r, files in results}
    require(len(pins)==len(CELLS), "Missing audit record")
    columns = dict.fromkeys(k for row in rows for k in row)
    write_csv(base/"audit.csv", [columns | row for row in rows])
    action_rows = []
    for arm in ARMS:
        group = [r for r in rows if r["policy"] == arm]
        row = actions(group, 30, arm)
        for key in ("priority_batches", "priority_changed", "pair_saved_s"):
            row[key] = sum(r.get(key,0) for r in group)
        action_rows.append(row)
    write_csv(base/"actions.csv",action_rows)
    samples = {}
    for arm in (*CONTROLS, *ARMS):
        samples[arm] = {}
        for s in SEEDS:
            path = folder(base,m.Cell(30,3,6,s,arm))
            files = pins if arm in ARMS else plan["controls"]
            require(all(digest(path/k)==v for k,v in files[path.name].items()),"Changed job records")
            samples[arm][s] = read_json(path/"jobs.json")
            require(len(samples[arm][s])==320, "Missing jobs")
    summary, pairs, subsets = summarize(samples)
    write_csv(base/"summary.csv",summary)
    write_csv(base/"pairs.csv",pairs)
    write_csv(base/"subsets.csv",subsets)
    require(plan==design(arena), "Changed policy or source during review")
    write_json(base/"audit.json",dict(complete_matrix=True, post_hoc=True, independent_sample=False,
               freeze_sha256=digest(base/"freeze.json"), files=pins, controls=plan["controls"],
               runs=len(rows), jobs=sum(r["jobs"] for r in rows), rounds=sum(r["rounds"] for r in rows),
               budget_violations=0,rate_mismatches=0,counts=auditor.aggregate(rows),
               archive_audit_sha256=plan["archive_audit_sha256"],
               auditors={k:auditor.code(k) for k in ("task4_2_stream_check", "task4_2_priority_check",
                                                    "task4_2_audit","task3_9_audit","task3_9_slots")},
               scope="Task 4.0 streams 4101 and 4102 reuse development source jobs 4001-4004. "
                     "4103 and 4104 use source 4005-4008. All windows are historical. "
                     "Intervals from four windows and two-window subsets are descriptive only.",
               output_sha256={k:digest(base/k) for k in ("audit.csv", "actions.csv", "summary.csv",
                                                        "pairs.csv", "subsets.csv")}))
    for r in summary:
        print(r["policy"], r["control"], round(r["gain_pct"], 4), r["wins"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--arena",type=Path,default=m.ARENA)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--one",type=int,help=argparse.SUPPRESS)
    parser.add_argument("--sha",help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.one is not None:
        one(a.base.resolve(),a.arena.resolve(),a.one,a.sha)
    else:
        if not a.audit:
            launch(a.base.resolve(),a.arena.resolve(),a.workers,a.resume)
        review(a.base.resolve(),a.arena.resolve(),a.workers)
