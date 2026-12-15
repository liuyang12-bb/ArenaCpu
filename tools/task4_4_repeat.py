"""Check identical host trajectories and replay both the unmodified resource order and Priority."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require
from task4_2_repeat import signatures
import task4_4_matrix as m
import task4_4_run as runner


def signature(path):
    files,moves=signatures(path)
    return files,moves,read_json(path/"bridge.json")["orders"]


def repeat(base):
    m.verify(base,m.ARENA)
    audit=read_json(base/"audit.json")
    require(audit["complete_matrix"] and audit["freeze_sha256"]==digest(base/"freeze.json"),"Missing audit")
    def pinned(c):
        path=m.folder(base,c)
        require(all(digest(path/k)==v for k,v in audit["files"][path.name].items()),"Changed reference")
        return signature(path)

    host_check=[]
    for s in m.SEEDS:
        fixed=pinned(m.Cell(30,3,6,s,"no_host"))
        cache=pinned(m.Cell(30,3,6,s,"no_cpu"))
        host_check.append(dict(seed=s,identical=fixed==cache,
                               fields={k:v==cache[0][k] for k,v in fixed[0].items()}))
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")
    def replay(arm):
        c=m.Cell(30,3,6,m.SEEDS[0],arm)
        reference=pinned(c)
        with TemporaryDirectory(dir=base/"logs") as tmp:
            dest=Path(tmp)
            for name in ("freeze.json","addendum.json"):
                shutil.copyfile(base/name,dest/name)
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--base",str(dest),
                            "--worker",arm],env=env,check=True)
            observed=signature(m.old.local(dest,c))
            require(observed==reference,"Fresh trajectory differs for "+arm)
        return dict(policy=arm,seed=c.seed,matched=observed[0],moves=len(observed[1]),orders=len(observed[2]))
    (base/"logs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(replay,("resource","priority")))
    write_json(base/"repeat.json",dict(replayed=results,no_cpu_vs_no_host=host_check,
               audit_sha256=digest(base/"audit.json"),script_sha256=digest(Path(__file__))))
    print("Fresh matches",len(results),"host-equal windows",sum(r["identical"] for r in host_check))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--worker",choices=("resource","priority"))
    args=p.parse_args()
    base=args.base.resolve()
    if not args.worker:
        repeat(base)
    else:
        # Reuse the 4.4 hooks even for archived Priority. Redirect outputs to scratch only.
        c=m.Cell(30,3,6,m.SEEDS[0],args.worker)
        with patch.object(m,"REUSED",()),patch.object(m,"folder",m.old.local):
            runner.one(base,m.ARENA,c,digest(base/"freeze.json"),digest(base/"addendum.json"))
