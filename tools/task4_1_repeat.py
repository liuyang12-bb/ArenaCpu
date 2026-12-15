"""Repeat the first preselected test cell in a temporary directory and compare trajectories."""
import argparse
import gzip
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require
import task4_1_matrix as m


def signatures(directory):
    values={"jobs.json":digest(directory/"jobs.json")}
    for key in ("rounds","slots","targets"):
        with gzip.open(directory/(key+".jsonl.gz"),"rb") as f:
            values[key]=sha256(f.read()).hexdigest()
    return values,read_json(directory/"bridge.json")["moves"]


def repeat(base,arena):
    plan=m.verify(base,arena)
    sha=digest(base/"freeze.json")
    require(plan["stage"]=="test","Choose standard results")
    order=[c for c in m.cells(plan) if c.policy!="share"]
    cell=next(c for c in order if c.policy==plan["selection"]["winner"] and c.mix==30)
    original=m.folder(base,cell)
    require(read_json(original/"complete.json")==dict(freeze_sha256=sha,run_sha256=digest(original/"run.json")),
            "Incomplete original")
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(dir=base) as scratch:
        root=Path(scratch)
        shutil.copyfile(base/"freeze.json",root/"freeze.json")
        shutil.copytree(m.source(base,cell),m.source(root,cell))
        subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("task4_1_run.py")),
                        "--base",str(root),"--arena",str(arena),"--one",str(order.index(cell)),"--sha",sha],
                       check=True,env=env)
        hashes,moves=signatures(original)
        require((hashes,moves)==signatures(m.folder(root,cell)),"Different trajectories or paired moves")
    write_json(base/"repeat.json",dict(cell=cell._asdict(),freeze_sha256=sha,script_sha256=digest(Path(__file__)),
               matching_uncompressed_sha256=hashes,matching_moves=len(moves)))
    print("Reproduced",original.name,len(moves),"paired moves")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=m.BASE)
    parser.add_argument("--arena",type=Path,default=m.ARENA)
    options=parser.parse_args()
    repeat(options.base.resolve(),options.arena.resolve())
