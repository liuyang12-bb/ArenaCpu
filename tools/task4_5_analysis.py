"""Aggregate the verified multi-queue trials, preserving both the baseline and matched ordering."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import check_pair,load_run
from task3_1_audit import require
from task3_3_load import write_csv
import task4_3_analysis as stat
from task4_3_matrix import FILES
import task4_5_matrix as m
from task4_5_audit import COUNTERS

CONTRASTS=tuple((p,"share_fifo") for p in m.POLICIES[1:])+(
    ("joint_short","share_short"),("joint_backfill","share_backfill"),
    ("joint_short","joint_fifo"),("joint_backfill","joint_fifo"),("joint_short","joint_backfill"))
EXTRA=tuple(k for k in COUNTERS if k.startswith("mq_"))+(
    "slot_resumes","cpu_changed_job_rounds","ram_changed_job_rounds","running_type_changes")


def tier_stats(blocks,groups):
    """Bin by original label, unaffected by subsequent promotions."""
    full=np.vstack(blocks)
    labels=np.concatenate(groups)
    require(len(labels)==len(full) and set(labels)=={1,2,3},"Wrong initial priorities")
    for tier in (1,2,3):
        arr=full[labels==tier]
        values=stat.sample([arr],np.ones((1,1),dtype=int))
        yield dict(level=tier,jobs=len(arr),**{k+"_s":float(v[0]) for k,v in values.items()})


def cohort(base,scenario,records,pins,tables):
    w=stat.weights(len(m.SEEDS))
    blocks=defaultdict(list)
    groups=[]
    times=defaultdict(list)
    counters=defaultdict(list)
    frozen=digest(base/"freeze.json")
    for seed in m.SEEDS:
        for p in m.POLICIES:
            c=m.Cell(scenario,seed,p)
            path=m.folder(base,c)
            files=pins[path.name]
            require(set(FILES)<=files.keys() and
                    all(digest(path/k)==v for k,v in files.items()),"Changed replay "+path.name)
            run=load_run(path)
            row=records[path.name]
            require(all(str(v)==row[k] for k,v in c._asdict().items()) and
                    run.manifest["variant"]==p and run.manifest["freeze_sha256"]==frozen and
                    run.manifest["levels_sha256"]==digest(m.level_path(base,c)),
                    "Unexpected arm, priority or clock")
            if p=="share_fifo":
                ref=run
                labels=m.levels(base,c)
                groups.append(np.array([labels[j] for j in sorted(run.jobs)],dtype=int))
            check_pair(run,ref)
            blocks[p].append(stat.pack(run))
            times[p].append(stat.timing(path,run,row,files))
            counters[p].append({k:int(row.get(k) or 0) for k in EXTRA})
    samples={}
    header=dict(scenario=scenario,period_min=m.PERIODS[scenario]*5)
    for p in m.POLICIES:
        values=samples[p]=stat.sample(blocks[p],w)
        for i,s in enumerate(m.SEEDS):
            tables["runs"].append(dict(**header,seed=s,policy=p,
                **{k+"_s":float(v[i+1]) for k,v in values.items()},**counters[p][i],
                **stat.overhead([times[p][i]])))
        totals={k:sum(row[k] for row in counters[p]) for k in EXTRA}
        require(totals["mq_new_starts"]+totals["mq_pending_starts"]==2560 and
                totals["mq_violations"]==totals["slot_resumes"]==0,"Invalid MQ outcomes")
        tables["actions"].append(dict(**header,policy=p,**totals,**stat.overhead(times[p])))
        tables["arms"].append(dict(**header,policy=p,
            **{k+"_min":float(x[0])/60 for k,x in values.items()},
            gain_pct=float(stat.gain(values["mean_jct"],samples["share_fifo"]["mean_jct"])[0])))
        for tier in tier_stats(blocks[p],groups):
            tables["tiers"].append(dict(**header,policy=p,**tier))
    for p,ref in CONTRASTS:
        summary,pairs=stat.contrast(dict(**header,policy=p,control=ref),m.SEEDS,blocks[p],blocks[ref],
                                    samples[p],samples[ref])
        tables["summary"].append(summary)
        tables["pairs"].extend(pairs)


def analyze(base,arena):
    plan=m.verify(base,arena)
    audit=read_json(base/"audit.json")
    require(audit["complete_matrix"] and audit["freeze_sha256"]==digest(base/"freeze.json") and
            audit["csv_sha256"]==digest(base/"audit.csv") and
            audit["budget_violations"]==audit["rate_mismatches"]==audit["mq_violations"]==0 and
            audit["auditors"]==m.code(audit["auditors"]),"Stale or incomplete audit")
    with (base/"audit.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    records={r["run"]:r for r in rows}
    require(len(records)==len(rows)==plan["cells"]==audit["runs"]==240 and
            records.keys()==audit["files"].keys() and
            audit["jobs"]==sum(int(r["jobs"]) for r in rows)==76800 and
            audit["rounds"]==sum(int(r["rounds"]) for r in rows),"Incomplete run matrix")
    tables=defaultdict(list)
    for scenario in m.SCENARIOS:
        cohort(base,scenario,records,audit["files"],tables)
    hashes={}
    for name,items in tables.items():
        path=base/(name+".csv")
        write_csv(path,items)
        hashes[path.name]=digest(path)
    write_json(base/"analysis.json",dict(freeze_sha256=digest(base/"freeze.json"),
             audit_sha256=digest(base/"audit.json"),output_sha256=hashes,
             tools=m.code(("task4_5_analysis","task4_3_analysis","task3_6_analysis","task3_3_analysis")),
             seeds=m.SEEDS,contrasts=CONTRASTS,bootstrap_draws=5000,bootstrap_seed=3301,
             unit="Pooled through drain. Paired whole-window bootstrap within each condition. "
                  "Conditions share the same jobs. Tiers use the initial label. "
                  "Gains are relative to the named control within scenario."))
    for r in tables["summary"]:
        if r["policy"].startswith("joint_"):
            print(r["scenario"],r["policy"],r["control"],"%.2f [%.2f, %.2f] %d/8 >20"%(
                    r["gain_pct"],r["lo95"],r["hi95"],r["over20_hits"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=m.BASE)
    parser.add_argument("--arena",type=Path,default=m.ARENA)
    args=parser.parse_args()
    analyze(args.base.resolve(),args.arena.resolve())
