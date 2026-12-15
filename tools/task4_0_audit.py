"""Independently reconstruct the paired ledgers and native slot transitions before analysis."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import load_run, signature
from task3_1_audit import require
from task3_2_validate import code
from task3_3_audit import ORACLE
from task3_3_load import write_csv
from task3_8_analysis import FILES, PAIRED_INPUTS
from task3_8_audit import same_inputs
from task3_9_audit import native
import task4_0_matrix as m


def policy_checks(arm,stats):
    require(not stats.get("alternate_attempts",0),"Extra search")
    if arm in m.ARMS:
        require(0<stats["arrival_batches"]<=stats["slot_decisions"] and stats["positive_gpu_trials"]>0,
                "No new-job priority or upgrade calls")
        if arm!="short":
            require(stats.get("fit_service_calls",0)>0,"No marginal score")
        if arm in ("joint","compact"):
            require(stats.get("preview_candidates",0)>=2*stats.get("fit_multiple",0),"Missing fit previews")
    if arm!="compact":
        require(not stats.get("first_proposals",0),"Unexpected alternate proposal")
    require(0<=stats.get("first_accepted",0)<=stats.get("first_proposals",0),"Impossible proposal counts")


def inspect(cell,base,jobs,controls,archived):
    path=m.folder(base,cell)
    ref=m.folder(base,cell._replace(policy="share"))
    files={k:digest(path/k) for k in FILES}
    inputs=m.source(base,cell)
    nodes=topology(inputs/m.hold.SPEC)
    run,control=load_run(path),load_run(ref)
    info=run.manifest
    require(signature(info,cell._fields)==tuple(cell) and info["freeze_sha256"]==digest(path.parent.parent/"freeze.json")
            and signature(info,PAIRED_INPUTS)==signature(control.manifest,PAIRED_INPUTS)
            and run.origin==control.origin and info["rounds"]==control.manifest["rounds"] and
            info["ram"]==62.5 and info["supply"]==1.1 and len(run.jobs)==jobs and
            sum(n for _,n in nodes.values())==128 and not info["capped"],"Unpaired run")
    same_inputs(list(run.jobs.values()),control.jobs)
    if cell.policy=="share":
        require(all(digest(path/k)==v for k,v in controls[path.name].items()),"Control artifacts changed")
    else:
        require(read_json(path/"complete.json")==dict(run_sha256=files["run.json"],
                freeze_sha256=info["freeze_sha256"]),"Unfinished run")
        if path.parent.parent!=base:
            require(files==archived[path.name],"Reused development baseline changed")
    for k in ("overhead","arena_commit","catalog_sha256","arena_db_sha256","fast_quiet","fast",
              "input_map","executor_sha256","fast_sha256","guard_sha256","capped"):
        require(info[k]==control.manifest[k],"Changed "+k)
    stats=native(path,run,nodes,read_json(ORACLE/"gpu_rates.json"),read_json(CATALOG))
    policy_checks(cell.policy,stats)
    evidence=run.metrics["gpu_rounds_by_lookup"]
    return dict(run=path.name,**cell._asdict(),jobs=jobs,rounds=run.metrics["rounds"],
                scheduler_s=run.metrics["schedule_total_wall_s"],exact_gpu_rounds=evidence.get("exact",0),
                fallback_gpu_rounds=evidence.get("native_fallback",0),**stats),files


def audit(base,arena,workers):
    frozen=m.verify(base,arena)
    cells=m.cells(frozen)
    ref=read_json(m.archive(base,cells[0])/"audit.json")
    controls={r["run"]:r["artifact_sha256"] for r in ref["runs"]}
    archived={}
    if frozen["stage"]=="dev":
        archived=read_json(m.previous.BASE/"audit.json")["files"]
    actual={p for p in (base/"runs").iterdir() if p.is_dir()}
    require(actual=={m.folder(base,c) for c in cells if m.folder(base,c).parent==base/"runs"},
            "Missing or extra run directory")
    call=partial(inspect,base=base,jobs=frozen["jobs"],controls=controls,archived=archived)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=list(pool.map(call,cells))
    rows=[r for r,_ in data]
    keys=dict.fromkeys(k for r in rows for k in r)
    write_csv(base/"audit.csv",[keys | r for r in rows])
    summary=dict(complete_matrix=True,freeze_sha256=digest(base/"freeze.json"),
                 files={r["run"]:d for r,d in data},runs=len(cells),jobs=sum(r["jobs"] for r in rows),
                 rounds=sum(r["rounds"] for r in rows),budget_violations=0,rate_mismatches=0,
                 csv_sha256=digest(base/"audit.csv"),control_audit_sha256=frozen["control_audit_sha256"],
                 auditors={n:code(n) for n in ("task4_0_audit","task3_9_audit","task3_9_slots",
                                                "task3_8_audit","task3_2_audit","task3_1_audit")})
    write_json(base/"audit.json",summary)
    print(frozen["stage"],len(data),"slot-checked,",summary["jobs"],"jobs",summary["rounds"],"rounds")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    audit(a.base.resolve(),a.arena.resolve(),a.workers)
