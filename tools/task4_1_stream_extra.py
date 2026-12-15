"""Post-hoc stream ablations. Keep all original controls, jobs, schedules and selection intact."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import read_json,write_json,digest
from task3_1_audit import require
from task3_3_load import write_csv
import task4_1_matrix as m

NEW=("density","transfer")
original_folder=m.folder
original_source=m.source


def source(base,cell):
    return original_source(base.parent/"stream",cell)


def folder(base,cell):
    return original_folder(base if cell.policy in NEW else base.parent/"stream",cell)


def design(base,arena):
    stream=base.parent/"stream"
    plan=m.verify(stream,arena)
    audit=read_json(stream/"audit.json")
    require(plan["policies"]==["share","compact","reclaim"] and
            audit["complete_matrix"] and audit["freeze_sha256"]==digest(stream/"freeze.json")
            and read_json(stream/"analysis.json")["audit_sha256"]==digest(stream/"audit.json"),
            "Expected completed primary stream group")
    return dict(plan,stage="exploratory",post_hoc=True,policies=["share","compact",*m.ARMS],cells=20,
                parent_audit=digest(stream/"audit.json"),parent_analysis=digest(stream/"analysis.json"),
                extra_sha256=digest(Path(__file__)),extra_policies=list(NEW))


def worker(base,arena,i,sha):
    import task4_1_run as runner
    plan=read_json(base/"freeze.json")
    require(digest(base/"freeze.json")==sha and digest(Path(__file__))==plan["extra_sha256"]
            and all(digest(Path(__file__).with_name(k+".py"))==h for k,h in plan["modules"].items()),
            "Exploratory worker drift")
    cell=[c for c in m.cells(plan) if c.policy in NEW][i]
    with patch.object(m,"source",source):
        runner.execute(base,arena,cell,sha)


def launch(base,arena,plan,workers):
    sha=digest(base/"freeze.json")
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")
    batch=[c for c in m.cells(plan) if c.policy in NEW]
    def run(i):
        path=folder(base,batch[i])
        if path.exists():
            require(read_json(path/"complete.json")==dict(freeze_sha256=sha,run_sha256=digest(path/"run.json")),
                    "Partial run")
            return
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--base",str(base.parent),
                        "--arena",str(arena),"--one",str(i),"--sha",sha],env=env,check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run,range(len(batch))))


def evaluate(base,plan):
    import task4_1_audit as auditor
    import task4_1_analysis as analyzer
    import task4_1_diagnostics as diagnostics
    import task4_1_verify as verifier
    stream=base.parent/"stream"
    controls={r["run"]:r["artifact_sha256"] for r in read_json(stream/"holdout/audit.json")["runs"]}
    archived=read_json(stream/"audit.json")["files"]
    cells=m.cells(plan)
    require(set((base/"runs").iterdir())=={folder(base,c) for c in cells if c.policy in NEW},
            "Unplanned extra runs")
    with patch.object(m,"source",source),patch.object(m,"folder",folder):
        data=[auditor.inspect(c,base,plan["jobs"],controls,archived) for c in cells]
        rows=[r for r,_ in data]
        keys=dict.fromkeys(k for r in rows for k in r)
        write_csv(base/"audit.csv",[keys|r for r in rows])
        write_json(base/"audit.json",dict(complete_matrix=True,post_hoc=True,freeze_sha256=digest(base/"freeze.json"),
                   files={row["run"]:files for row,files in data},runs=len(rows),budget_violations=0,
                   rate_mismatches=0,csv_sha256=digest(base/"audit.csv"),auditor_sha256=digest(Path(auditor.__file__)),
                   new_runs=sum(r["policy"] in NEW for r in rows),
                   new_rounds=sum(r["rounds"] for r in rows if r["policy"] in NEW),
                   pair_totals=auditor.aggregate([r for r in rows if r["policy"] in NEW])))
        result=analyzer.analyze(base)
        diagnostics.diagnose(base)
        history={}
        for c in cells:
            path=folder(base,c)
            jobs=read_json(path/"jobs.json")
            cutoff=read_json(path/"run.json")["rounds"]
            for j in jobs:
                j["submission_s"]=min(j["jct_s"],(cutoff-j["arrive_round"])*300)
                j["drain_s"]=j["jct_s"]-j["submission_s"]
            history[c.mix,c.policy,c.seed]=jobs
        verifier.verify_table(base,plan,result,history)
        print("Verified 8 extra runs with 12 archived runs. Post-hoc comparisons only.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=m.BASE)
    parser.add_argument("--arena",type=Path,default=m.ARENA)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--one",type=int,help=argparse.SUPPRESS)
    parser.add_argument("--sha",help=argparse.SUPPRESS)
    args=parser.parse_args()
    base,arena=args.base.resolve()/"stream_extra",args.arena.resolve()
    if args.one is not None:
        worker(base,arena,args.one,args.sha)
    else:
        plan=design(base,arena)
        if not base.exists():
            base.mkdir()
            write_json(base/"freeze.json",plan)
        require(read_json(base/"freeze.json")==plan,"Changed exploratory design")
        launch(base,arena,plan,args.workers)
        require(design(base,arena)==plan,"Archived controls changed")
        evaluate(base,plan)
