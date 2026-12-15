"""Run the locked native adapters and an unchanged Staged diagnostic in isolated processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_3_audit import ORACLE
import task3_9_matrix as matrix
import task3_9_trace


def replay(base, arena, cell, sha):
    import task3_7_run as runner
    from task3_9_policy import Bridge
    from task3_8_validation import Staged
    import task3_8_plan as plan
    import task3_8_run as prior

    out, src = matrix.folder(base,cell), matrix.source(base,cell)
    if out.exists():
        raise FileExistsError(out)
    if cell.policy == "free":
        planner = plan.Planner

        def factory(nodes,rates,catalog,cpu,policy):
            return Staged(planner,nodes,rates,catalog,cpu,True)

        with patch.object(plan,"Planner",factory), patch.object(prior.matrix,"SOURCES",base/"holdout"):
            prior.replay(base,cell,sha)
    else:
        bridge = []
        nodes = topology(src/matrix.hold.SPEC)
        rates = read_json(ORACLE/"gpu_rates.json")

        def init(engine):
            bridge.append(Bridge(engine,cell.policy,nodes,rates,out))
            bridge[0].install()

        legacy = matrix.legacy(cell)._replace(policy="share")
        try:
            with patch.object(runner.matrix,"folder",lambda *_:out), \
                    patch.object(runner.matrix,"inputs",lambda *_:src), task3_9_trace.capture(out,init):
                runner.replay(base,arena,legacy,sha)
        finally:
            for obj in bridge:
                write_json(out/"bridge.json",obj.close())
        manifest = read_json(out/"run.json")
        manifest.update(policy=cell.policy,execution_policy="active",move_ram=True,
                        bridge_sha256=digest(out/"bridge.json"),slots_sha256=digest(out/"slots.jsonl.gz"),
                        targets_sha256=digest(out/"targets.jsonl.gz"))
        write_json(out/"run.json",manifest)
    write_json(out/"complete.json",{"run_sha256":digest(out/"run.json"),"freeze_sha256":sha})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=matrix.BASE)
    p.add_argument("--arena",type=Path,default=matrix.ARENA)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--one",type=int,help=argparse.SUPPRESS)
    p.add_argument("--sha",help=argparse.SUPPRESS)
    a=p.parse_args()
    base,arena=a.base.resolve(),a.arena.resolve()
    frozen=read_json(base/"freeze.json")
    cells=matrix.cells(frozen["seeds"])
    sha=digest(base/"freeze.json")
    if a.one is not None:
        require(sha==a.sha and cells[a.one].policy!="share","Changed protocol or bad arm")
        return replay(base,arena,cells[a.one],sha)
    matrix.verify(base,arena)
    queue=[]
    for i,cell in enumerate(cells):
        if cell.policy=="share":
            continue
        path=matrix.folder(base,cell)
        if path.exists():
            require(a.resume and (path/"complete.json").exists() and read_json(path/"complete.json")==
                    {"run_sha256":digest(path/"run.json"),"freeze_sha256":sha},f"Existing or partial run {path}")
        else:
            queue.append(i)
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")

    def launch(i):
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--base",str(base),
             "--arena",str(arena),"--one",str(i),"--sha",sha]
        subprocess.run(cmd,env=env,check=True)
        print("OK",matrix.folder(base,cells[i]).name,flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for block in [queue[:3],queue[3:]]:
            list(pool.map(launch,block))
    matrix.verify(base,arena)


if __name__=="__main__":
    main()
