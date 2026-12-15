"""Replay the selected strategy on the first new window and compare physical trajectories."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require
from task4_2_repeat import signatures
import task4_3_matrix as matrix


def signatures43(path):
    files,moves=signatures(path)
    bridge=read_json(path/"bridge.json")
    return files,dict(moves=moves,orders=bridge["orders"],releases=bridge["releases"])


def repeat(base,arena):
    plan=matrix.verify(base,arena)
    require(plan["stage"]=="test","Repeat the selected test strategy")
    candidates=[c for c in matrix.cells(plan) if c.policy!="share"]
    first=next(c for c in candidates if c.policy==plan["primary"])
    path=matrix.folder(base,first)
    frozen=digest(base/"freeze.json")
    require(read_json(path/"complete.json")==dict(freeze_sha256=frozen,run_sha256=digest(path/"run.json")),
            "Missing reference run")
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")
    with TemporaryDirectory(dir=base) as tmp:
        dest=Path(tmp)
        shutil.copyfile(base/"freeze.json",dest/"freeze.json")
        shutil.copytree(matrix.source(base,first),matrix.source(dest,first))
        cmd=[sys.executable,"-B",str(Path(__file__).with_name("task4_3_run.py")),"--arena",str(arena),
             "--base",str(dest),"--one",str(candidates.index(first)),"--sha",frozen]
        subprocess.run(cmd,env=env,check=True)
        files,events=signatures43(path)
        require((files,events)==signatures43(matrix.folder(dest,first)),"Replay differs")
    result=dict(cell=first._asdict(),freeze_sha256=frozen,script_sha256=digest(Path(__file__)),
                matching_uncompressed_sha256=files,matched={k:len(v) for k,v in events.items()})
    write_json(base/"repeat.json",result)
    print("Reproduced",path.name,result["matched"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=matrix.BASE)
    p.add_argument("--arena",type=Path,default=matrix.ARENA)
    a=p.parse_args()
    repeat(a.base.resolve(),a.arena.resolve())
