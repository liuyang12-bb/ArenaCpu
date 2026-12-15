"""Post-hoc return of the already frozen Staged arm to the original four workloads."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import partial
import gzip
import io
import os
from pathlib import Path
import argparse
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
import task3_8_audit as audit
import task3_8_analysis as stats
import task3_8_validation as valid

m=valid.m
BASE=m.BASE/"recheck"
CELLS=tuple(m.Cell(*s,seed,"staged") for s in m.SCENARIOS for seed in m.SEEDS)
ARMS=("share","preview","shared","joint","staged")


def replay(base, sha, cell):
    import task3_8_plan as plan
    original=plan.Planner

    def staged(nodes,rates,catalog,cpu,policy):
        require(policy=="staged","Not Staged")
        return valid.Staged(original,nodes,rates,catalog,cpu,True)

    with patch.object(plan,"Planner",staged):
        return valid.replay.replay(base,cell,sha)


def evaluate(base,sha):
    main=read_json(m.BASE/"audit.json")
    require(main["freeze_sha256"]==digest(m.BASE/"freeze.json"),"Source identity mismatch")
    catalog=read_json(CATALOG)
    rates=read_json(m.prior.prior.ORACLE/"gpu_rates.json")
    tables=defaultdict(list)
    checks=[]
    for s in m.SCENARIOS:
        by_seed={}
        for seed in m.SEEDS:
            group=by_seed[seed]={}
            for arm in ARMS:
                cell=m.Cell(*s,seed,arm)
                if arm=="staged":
                    path=m.folder(base,cell)
                    nodes=topology(m.source(cell)/m.prior.SPEC)
                    with redirect_stdout(io.StringIO()):
                        checks.append(audit.validate((cell,path,group["share"],nodes),base/"ledger_cache",
                                                     sha,rates,catalog,True))
                else:
                    path=m.control(cell) if arm in m.CONTROLS else m.folder(m.BASE,cell)
                    require(all(digest(path/name)==main["files"][path.name][name] for name in stats.FILES),
                            "Source changed")
                run=group[arm]=stats.load_run(path)
                with gzip.open(path/"rounds.jsonl.gz","rb") as stream:
                    run.metrics["placements"]=stats.exposure(run,map(loads,stream),m.prior.CAPACITY)
        labels=dict(zip(stats.AXES,s))
        stats.check_group(labels,by_seed,ARMS)
        out=stats.analyze_group(labels,by_seed,ARMS,[("staged",p) for p in ARMS[:-1]])
        for k,rs in out.items():
            tables[k].extend(rs)
    for k,rs in tables.items():
        write_csv(base/(k+".csv"),rs)
    write_json(base/"analysis.json",dict(freeze_sha256=sha,checks=checks,
        output_sha256={k:digest(base/k) for k in ("runs.csv","summary.csv","pairs.csv")},
        scope="Post-hoc reproduction on original workloads. Not independent validation."))
    print(len(checks),"Staged rechecks verified")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    base=a.base.resolve()
    m.verify()
    other=valid.verify(valid.h.BASE)
    config=valid.spec(valid.h.BASE)
    config.update(validation_freeze_sha256=other,policies=["staged"],cells=len(CELLS),
                  scope="Post-hoc Staged recheck",source_sha256=digest(Path(__file__)),
                  previous_freeze_sha256=digest(m.SOURCES/"freeze.json"))
    if not a.resume:
        require(not (base/"freeze.json").exists(),"Use --resume")
        write_json(base/"freeze.json",config)
    require(read_json(base/"freeze.json")==config,"Source drift")
    sha=digest(base/"freeze.json")
    os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONHASHSEED="0")
    missing=[c for c in CELLS if not (m.folder(base,c)/"metrics.json").exists()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name, seconds in pool.map(partial(replay,base,sha),missing):
            print(name,seconds,flush=True)
    evaluate(base,sha)
