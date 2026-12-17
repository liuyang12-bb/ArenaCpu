"""Fill the 32 missing W1 cells with the frozen Task 4.14 replay and audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys
from unittest.mock import patch

from task4_4_verify import digest, require
from task2_8_prepare import ROOT, read_json, write_json
from task4_7_matrix import code
import task4_14_run as replay


RESULTS = ROOT/"results"
BASE = RESULTS/"task4_24a"
W1 = "w90-quad-250"
CONTROLS = ("Sia-MIP","Gavel-TP","AFS-L","AFS-Host")
PANELS = ("w90-quad-250","w90-quad-125","w60-normal-250","raw250","norm250")
POLICIES = ("S0","SRTF-Tune",*CONTROLS,"Joint")


def design():
    old = read_json(RESULTS/"task4_14/protocol.json")
    require(old==replay.protocol(),"4.14 dependencies or frozen controls changed")
    root = RESULTS/"task4_21c"
    verify = read_json(root/"audit.json")
    require(verify["verified"] and verify["protocol"]==digest(root/"protocol.json")
            and verify["uncompressed_sha256"]["runs.csv"]==digest(root/"runs.csv"),"Missing W1")
    return dict(stage="task4_24a",panels=list(PANELS),policies=list(POLICIES),group="B",
                cells=[[W1,"B",s,a] for a in CONTROLS for s in replay.SEEDS],jobs=320,
                period_s=300,route="ends",cards=128,cpu_per_gpu=6,cache_per_gpu=62.5,
                inputs=digest(root/"inputs"/W1/"freeze.json"),audit_421c=digest(root/"audit.json"),
                reference=digest(RESULTS/"task4_14/protocol.json"),python=old["python"],scipy=old["scipy"],
                modules=old["modules"]|code(("task4_24a_run","task4_22_srtf")),
                bootstrap=old["bootstrap"],primary=old["objective"])


def one(cell,stamp,deep):
    import task4_14_replay as engine
    from task4_22_srtf import inputs
    old = engine.PARENT

    def requests(*args):
        # Same sealed W1/W2 requests as in 4.22. Only the loader budget differs.
        with patch.object(engine,"PARENT",old):
            return inputs(*args)

    with patch.object(engine,"inputs",requests),patch.object(engine,"PARENT",RESULTS/"task4_21c/inputs"):
        return replay.one(BASE,stamp,tuple(cell),deep)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,choices=range(1,5),default=4)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    os.environ.update(PYTHONHASHSEED="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="-1")
    design_file = BASE/"protocol.json"
    plan = design()
    if not design_file.exists():
        require(not args.verify and not (BASE/"runs").exists(),"Missing protocol")
        for key in ("runs","logs"):
            (BASE/key).mkdir(parents=True,exist_ok=True)
        (BASE/".gitignore").write_bytes(b"/runs/\n/logs/\n")
        write_json(design_file,plan)
    require(plan==read_json(design_file),"Protocol mismatch")
    stamp = digest(design_file)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(one,c,stamp,args.verify) for c in plan["cells"]]
        for n,f in enumerate(as_completed(pending),1):
            print(n,*f.result(),flush=True)
    require(plan==design(),"Changed dependencies during execution")


if __name__=="__main__":
    main()
