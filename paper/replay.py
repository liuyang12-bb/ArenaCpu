"""Replay one of the 128 confirmation cells and compare every job to the paper ledger."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"


def main():
    import task4_24d_run as run
    from task4_14_stats import job_fields
    from task4_5_verify import clocks,metrics
    from task2_8_prepare import require_checkout,digest,read_json
    from task3_1_audit import require
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget",choices=("250","125"),default="250")
    parser.add_argument("--arm",choices=run.NATIVE+run.EXTERNAL,default="Joint")
    parser.add_argument("--seed",type=int,choices=run.SEEDS,default=62401)
    parser.add_argument("--arena",type=Path,default=ROOT/"repos/arena")
    args=parser.parse_args()
    sc="w90-quad-"+args.budget
    case=[sc,"B",args.seed,args.arm]
    archive=run.D
    spec=read_json(archive/"protocol.json")
    stamp=digest(archive/"protocol.json")
    frozen=read_json(archive/"inputs"/sc/"freeze.json")
    require(case in spec["experiments"] and frozen["protocol_sha256"]==stamp and
            run.code(spec["modules"])==spec["modules"],"Changed code or inputs")
    arena=args.arena.resolve()
    if args.arm in run.NATIVE:
        if not (arena/"database/prof_database.pkl").is_file():
            parser.error("Initialize the pinned repos/arena submodule or set --arena to its clean checkout.")
        require_checkout(arena,frozen["oracle"]["arena_commit"])
        require(digest(arena/"database/prof_database.pkl")==frozen["oracle"]["arena_db_sha256"],"Unexpected Arena DB")
    expected={}
    with gzip.open(archive/"jobs.csv.gz","rt",encoding="utf8",newline="") as f:
        for row in csv.DictReader(f):
            if row["scene"]==sc and row["arm"]==args.arm and int(row["seed"])==args.seed:
                expected[row["job"]]=job_fields(row)
    require(len(expected)==320,"Incomplete paper ledger")
    with TemporaryDirectory(prefix="check-424-",dir=ROOT) as temp:
        out=Path(temp)
        for sub in ("runs","logs"):
            (out/sub).mkdir()
        shutil.copytree(archive/"inputs",out/"inputs")
        shutil.copyfile(archive/"protocol.json",out/"protocol.json")
        with patch.object(run,"D",out),patch.object(run.joint.m,"ARENA",arena):
            if args.arm in run.NATIVE:
                import task3_3_run as launcher
                # Retain the original launcher's configuration and source integrity checks
                # without publishing its obsolete development run.
                legacy=ROOT/"results/task3_2/runs/r1440_c6_m62p5_s2901_joint_retry/run.json"
                def read_settings(p):
                    return read_json(ROOT/"paper/launcher.json" if p==legacy else p)
                with patch.object(launcher,"read_json",read_settings):
                    run.joint.run(run.source(sc),out,case,stamp)
                run.receipt(case,stamp)
            else:
                run.external(case,stamp,False)
            observed=read_json(run.path(case)/"jobs.json")
        require(len(observed)==320 and {j["job"] for j in observed}==set(expected),"Job set changed")
        for job in observed:
            ref=expected[job["job"]]
            require(all(job[key]==value for key,value in ref.items()),"Job mismatch "+job["job"])
        print(json.dumps(dict(scene=sc,seed=args.seed,arm=args.arm,matched_jobs=len(observed),
                              seconds=metrics({j["job"]:clocks(j) for j in observed})),indent=2))


if __name__=="__main__":
    if os.environ.get("PYTHONHASHSEED")!="0":
        env=dict(os.environ,PYTHONHASHSEED="0")
        raise SystemExit(subprocess.call([sys.executable,"-B","-X","utf8",*sys.argv],env=env))
    main()
