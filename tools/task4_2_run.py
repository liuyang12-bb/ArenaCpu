"""Run each policy in its own pinned, single-threaded Arena process."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest, read_json
from task3_1_audit import require
import task3_9_run as old
import task4_2_matrix as m


def execute(base, arena, cell, sha):
    import task3_9_policy as policy
    from task4_0_policy import Completion
    from task4_1_policy import Optimizer
    from task4_2_policy import Adaptive
    adapter={"compact":Completion,"transfer":Optimizer}.get(cell.policy,Adaptive)
    with patch.object(old,"matrix",m),patch.object(policy,"Bridge",adapter):
        old.replay(base,arena,cell,sha)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--one",type=int,help=argparse.SUPPRESS)
    p.add_argument("--sha",help=argparse.SUPPRESS)
    a=p.parse_args()
    base,arena=a.base.resolve(),a.arena.resolve()
    frozen=read_json(base/"freeze.json")
    sha=digest(base/"freeze.json")
    todo=[c for c in m.cells(frozen) if c.policy!="share" and
          m.folder(base,c).parent==base/"runs"]
    if a.one is not None:
        require(sha==a.sha and all(digest(Path(__file__).with_name(k+".py"))==v
                                   for k,v in frozen["modules"].items()),"Changed worker")
        return execute(base,arena,todo[a.one],sha)
    m.verify(base,arena)
    batch=[]
    for i,c in enumerate(todo):
        path=m.folder(base,c)
        if path.exists():
            require(a.resume and (path/"complete.json").is_file() and
                    read_json(path/"complete.json")==dict(run_sha256=digest(path/"run.json"),
                                                          freeze_sha256=sha),"Existing or partial run "+str(path))
        else:
            batch.append(i)
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")

    def launch(i):
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--base",str(base),
             "--arena",str(arena),"--one",str(i),"--sha",sha]
        subprocess.run(cmd,env=env,check=True)
        print("OK",m.folder(base,todo[i]).name,flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(launch,batch))
    m.verify(base,arena)


if __name__=="__main__":
    main()
