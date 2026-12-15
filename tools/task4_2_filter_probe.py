"""Separate post-hoc check of the Balance 1200-second saving filter on the 4.1 windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task3_1_audit import require
from task3_2_validate import code
from task3_3_load import write_csv
from task4_0_diagnostics import effect
import task4_2_audit as auditor
import task4_2_matrix as m

BASE = m.BASE/"filter_probe"
RECHECK = m.BASE/"recheck"
ARM = "unfiltered"
SEEDS = tuple(range(4201,4209))
CELLS = tuple(m.Cell(30,3,6,s,ARM) for s in SEEDS)
MODULES = ("task4_2_filter_probe", "task4_2_audit", "task4_0_diagnostics", "task3_3_analysis",
           "task3_9_audit", "task3_9_slots", "task3_8_audit", "task3_2_audit", "task3_1_audit")


def fingerprint(plan):
    raw = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def build(arena):
    source = m.build(RECHECK, arena, "recheck")
    require(tuple(source["seeds"]) == SEEDS and 30 in source["mixes"] and source["jobs"] == 160
            and "balance" in source["policies"] and ARM not in source["policies"], "Unexpected parent plan")
    plan = dict(source, stage="filter_probe", parent_plan_sha256=fingerprint(source), policies=[ARM],
                mixes=[30], cells=len(CELLS), primary=dict(mix=30,load=3,cpu=6,policy=ARM,control="share"),
                selection=None, post_hoc=True, parent_stage="recheck", filter_threshold_s=1e-9,
                horizon_s=1200, probe_modules={k:code(k) for k in MODULES},
                scope="Same eight Task 4.1 windows. Disable only the projected-time rejection in Balance. "
                      "No independent sample or role in policy selection.")
    plan["inputs"] = {m.source(RECHECK,c).name:source["inputs"][m.source(RECHECK,c).name] for c in CELLS}
    require(m.cells(plan) == CELLS and len(plan["inputs"]) == len(CELLS), "Wrong probe matrix")
    return plan


def verify(base=BASE, arena=m.ARENA):
    plan = read_json(base/"freeze.json")
    require(plan == build(arena), "Changed source, control or probe implementation")
    return plan


def prepare(base=BASE, arena=m.ARENA):
    require(not any((base/k).exists() for k in ("freeze.json", "runs", "audit.json")), "Use a fresh probe")
    plan = build(arena)
    write_json(base/"freeze.json", plan)
    return plan


@contextmanager
def without_filter():
    """Only the two worker-local references to the kind lookup change."""
    import task4_2_exchange as exchange
    import task4_2_policy as policy
    original = exchange.kinds
    require(policy.kinds is original, "Different candidate generators")

    def kinds(name):
        return original("balance" if name == ARM else name)

    with patch.object(exchange,"kinds",kinds), patch.object(policy,"kinds",kinds):
        yield


def one(base,arena,index,sha):
    require(index in range(len(CELLS)) and digest(base/"freeze.json")==sha, "Invalid probe or freeze")
    plan = read_json(base/"freeze.json")
    require(m.cells(plan)==CELLS and all(code(k)==v for k,v in
            {**plan["modules"], **plan["probe_modules"]}.items()), "Worker drift")
    from task4_2_run import execute
    with without_filter():
        execute(base,arena,CELLS[index],sha)


def run(base=BASE, arena=m.ARENA, workers=2, resume=False):
    require(1 <= workers <= 2,"Use one or two workers")
    verify(base,arena)
    sha = digest(base/"freeze.json")
    queue = []
    for i,c in enumerate(CELLS):
        path = m.folder(base,c)
        require(path.parent == base/"runs", "Refusing non-probe destination")
        if path.exists():
            require(resume and (path/"complete.json").is_file() and read_json(path/"complete.json") ==
                    dict(run_sha256=digest(path/"run.json"), freeze_sha256=sha), "Existing or partial probe")
        else:
            queue.append(i)
    env = dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")

    def launch(i):
        command = [sys.executable,"-B",str(Path(__file__).resolve()),"one","--base",str(base),"--arena",str(arena),
                   "--index",str(i),"--sha",sha]
        subprocess.run(command,env=env,check=True,stdout=subprocess.DEVNULL)
        print("Completed",CELLS[i].seed,flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(launch,queue))


def inspect(base,cell,controls,archived):
    # Register a new name only in this verifier process. All existing checks stay enabled,
    # including the ban on time rejections for arms outside Balance/Burst.
    with patch.dict(auditor.KINDS,{ARM:auditor.KINDS["balance"]}), patch.object(m,"ARMS",(*m.ARMS,ARM)):
        row, files = auditor.inspect(cell,base,160,controls,archived)
    if cell.policy in (ARM,"balance"):
        moves = read_json(m.folder(base,cell)/"bridge.json")["moves"]
        require(all(math.isfinite(x["saved_s"]) for x in moves), "Missing projected savings")
        row["would_fail_time_check"] = sum(x["saved_s"] <= 1e-9 for x in moves)
        if cell.policy == ARM:
            require(not row.get("pair_time_rejected",0), "Time filter enabled in probe")
    return row, files


def inspect_group(base, arms):
    archive = m.archive(base,CELLS[0])
    controls = {r["run"]:r["artifact_sha256"] for r in read_json(archive/"audit.json")["runs"]}
    archived = m.archive_files(base,"recheck")
    rows, pins = [], {}
    for c in CELLS:
        for arm in arms:
            cell = c._replace(policy=arm)
            row, files = inspect(base,cell,controls,archived)
            require(row["run"] not in pins, "Duplicate run")
            rows.append(row)
            pins[row["run"]] = files
    return rows,pins


def check_files(base, arm, pins):
    output = {}
    for cell in CELLS:
        path = m.folder(base,cell._replace(policy=arm))
        require(pins[path.name] == {name:digest(path/name) for name in auditor.FILES}, "Changed jobs or ledgers")
        records = read_json(path/"jobs.json")
        require(len(records)==160 and len({r["job"] for r in records})==160, "Missing jobs")
        output[cell.seed] = records
    return output


def compare(policy, control, new, old):
    require(set(new)==set(old)==set(SEEDS), "Unmatched probe windows")
    pairs = []
    for seed in SEEDS:
        a,b = new[seed],old[seed]
        auditor.same_inputs(a,{j["job"]:j for j in b})
        require(len(a)==len(b)==160, "Invalid cohort size")
        x,y = (sum(r["jct_s"] for r in jobs) for jobs in (a,b))
        pairs.append(dict(policy=policy, control=control, seed=seed, jobs=len(a), jct_sum_s=x,
                          control_jct_sum_s=y, gain_pct=100*(1-x/y), saved_s=(y-x)/len(a)))
    summary = dict(policy=policy,control=control,windows=len(pairs),jobs=sum(p["jobs"] for p in pairs),
                   **effect([(p["jct_sum_s"],p["control_jct_sum_s"]) for p in pairs]))
    for name, group in (("",new),("control_",old)):
        records = [r for s in SEEDS for r in group[s]]
        levels = sorted(r["jct_s"] for r in records)
        summary[name+"mean_jct_s"] = sum(levels)/len(records)
        summary[name+"p95_jct_s"] = levels[math.ceil(.95*len(records))-1]
        summary[name+"mean_queue_s"] = sum(r["queue_s"] for r in records)/len(records)
    summary["saved_s"] = summary["control_mean_jct_s"]-summary["mean_jct_s"]
    return summary,pairs


def audit(base=BASE,arena=m.ARENA):
    plan = verify(base,arena)
    require(set((base/"runs").iterdir()) == {m.folder(base,c) for c in CELLS}, "Unexpected probe outputs")
    rows,pins = inspect_group(base,(ARM,"share"))
    cols = dict.fromkeys(k for r in rows for k in r)
    write_csv(base/"audit.csv",[cols|r for r in rows])
    summary,pairs = compare(ARM,"share",check_files(base,ARM,pins),check_files(base,"share",pins))
    write_csv(base/"pairs.csv",pairs)
    write_csv(base/"summary.csv",[summary])
    extra = [r for r in rows if r["policy"]==ARM]
    result = dict(complete_matrix=True, freeze_sha256=digest(base/"freeze.json"), runs=len(extra), controls=8,
                  files=pins, budget_violations=0, rate_mismatches=0, post_hoc=True,
                  control_audit_sha256=plan["control_audit_sha256"], pair_totals=auditor.aggregate(extra),
                  would_fail_time_check=sum(r["would_fail_time_check"] for r in extra),
                  output_sha256={k:digest(base/k) for k in ("audit.csv","pairs.csv","summary.csv")},
                  primary=summary)
    write_json(base/"audit.json",result)
    print("Verified",len(extra),"probe runs and eight archived controls")
    return result


def evaluate(base=BASE,arena=m.ARENA):
    """Read only verified Balance cells. The full recheck audit may still be pending."""
    plan = verify(base,arena)
    prior = read_json(base/"audit.json")
    require(prior["complete_matrix"] and prior["freeze_sha256"]==digest(base/"freeze.json")
            and all(digest(base/k)==v for k,v in prior["output_sha256"].items()), "Stale probe audit")
    require(fingerprint(m.verify(RECHECK,arena))==plan["parent_plan_sha256"], "Wrong Balance experiment")
    rows,pins = inspect_group(RECHECK,("balance",))
    if (RECHECK/"audit.json").is_file():
        main = read_json(RECHECK/"audit.json")
        require(main["complete_matrix"] and main["freeze_sha256"]==digest(RECHECK/"freeze.json") and
                all(main["files"][k]==v for k,v in pins.items()), "Changed Balance audit")
    balance = check_files(RECHECK,"balance",pins)
    summaries,details = [],[]
    for arm in (ARM,"share"):
        entry,pairs = compare("balance",arm,balance,check_files(base,arm,prior["files"]))
        summaries.append(entry)
        details.extend(pairs)
    write_csv(base/"filter_pairs.csv",details)
    write_csv(base/"filter_summary.csv",summaries)
    result = dict(post_hoc=True, audit_sha256=digest(base/"audit.json"), files=pins,
                  recheck_freeze_sha256=digest(RECHECK/"freeze.json"), comparisons=summaries,
                  time_rejected=sum(r.get("pair_time_rejected",0) for r in rows),
                  unfiltered_would_fail=prior["would_fail_time_check"], balance_totals=auditor.aggregate(rows),
                  output_sha256={k:digest(base/k) for k in ("filter_pairs.csv","filter_summary.csv")},
                  method="Positive means lower pooled mean JCT for Balance. 5000 paired whole-window draws, "
                         "seed 3301. Differences include subsequent closed-loop effects on the same historical jobs.")
    write_json(base/"evaluation.json",result)
    print("Verified Balance comparisons")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare","run","one","verify","audit","evaluate"))
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--arena", type=Path, default=m.ARENA)
    p.add_argument("--workers", type=int, choices=(1,2), default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--index", type=int, help=argparse.SUPPRESS)
    p.add_argument("--sha", help=argparse.SUPPRESS)
    a=p.parse_args()
    base,arena=a.base.resolve(),a.arena.resolve()
    if a.action=="one":
        one(base,arena,a.index,a.sha)
    elif a.action=="run":
        run(base,arena,a.workers,a.resume)
    else:
        {"prepare":prepare,"verify":verify,"audit":audit,"evaluate":evaluate}[a.action](base,arena)
        print(a.action,"complete",digest(base/"freeze.json"))
