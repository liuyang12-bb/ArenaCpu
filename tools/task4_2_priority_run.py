"""Extra queue experiment after observing long-window waits. No role in primary selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require
import task4_2_matrix as m

STAGES=("stream","pressure","test","recheck")
source0=m.source


def stage(root,name):
    return root if name=="test" else root/name


def group(c):
    return {45:"stream",43:"pressure",44:"test",42:"recheck"}[c.seed//100]


def source(base,c):
    return source0(stage(base.parent,group(c)),c)


def cells(plans):
    return [c._replace(policy="priority") for name in STAGES for c in m.cells(plans[name]) if c.policy=="share"]


def design(root,arena):
    plans={name:m.verify(stage(root,name),arena) for name in STAGES}
    primary=plans["test"]
    require(all(a["modules"]==primary["modules"] and a["selection"]["winner"]=="balance"
                for a in plans.values()),"Different policies")
    jobs=cells(plans)
    require(len(jobs)==len(set(jobs))==27,"Incomplete historical coverage")
    return dict(stage="extra_priority",post_hoc=True,parent="balance",policies=["priority"],
                schedule=[c._asdict() for c in jobs],cells=len(jobs),
                parents={name:digest(stage(root,name)/"freeze.json") for name in STAGES},
                inputs={k:v for a in plans.values() for k,v in a["inputs"].items()},
                modules={**primary["modules"],**{n:digest(Path(__file__).with_name(n+".py")) for n in
                         ("task4_2_priority","task4_2_priority_run")}},
                **{k:primary[k] for k in ("task37_sha256","matrix37_sha256","versions","oracle","official")})


def one(base,arena,i,sha):
    frozen=read_json(base/"freeze.json")
    require(digest(base/"freeze.json")==sha and all(digest(Path(__file__).with_name(n+".py"))==v
            for n,v in frozen["modules"].items()),"Worker drift")
    cell=m.Cell(**frozen["schedule"][i])
    require(cell.policy=="priority" and m.folder(base,cell).parent==base/"runs","Unplanned output")
    from task4_2_run import execute
    from task4_2_priority import adapter
    import task4_2_policy as policy
    with patch.object(m,"source",source),patch.object(policy,"Adaptive",adapter(policy.Adaptive)):
        execute(base,arena,cell,sha)


def run(root,arena,workers,resume):
    base=root/"priority"
    plan=design(root,arena)
    if not base.exists():
        base.mkdir()
        write_json(base/"freeze.json",plan)
    require(read_json(base/"freeze.json")==plan,"Different exploratory run")
    sha=digest(base/"freeze.json")
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")
    batch=[]
    for i,row in enumerate(plan["schedule"]):
        path=m.folder(base,m.Cell(**row))
        if path.exists():
            require(resume and read_json(path/"complete.json")==dict(freeze_sha256=sha,run_sha256=digest(path/"run.json")),
                    "Partial output or missing --resume")
        else:
            batch.append(i)

    def launch(i):
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--base",str(root),"--arena",str(arena),
                        "--one",str(i),"--sha",sha],check=True,env=env)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(launch,batch))
    require(design(root,arena)==plan,"Different parent groups")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--one",type=int,help=argparse.SUPPRESS)
    p.add_argument("--sha",help=argparse.SUPPRESS)
    a=p.parse_args()
    root=a.base.resolve()
    if a.one is not None:
        one(root/"priority",a.arena.resolve(),a.one,a.sha)
    else:
        run(root,a.arena.resolve(),a.workers,a.resume)
