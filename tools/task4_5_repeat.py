"""Fresh replay of the first balanced FIFO baseline and joint shortest-first arm."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require
import task4_5_matrix as m
from task4_5_run import environment


def signatures(directory):
    manifest=read_json(directory/"run.json")
    require(read_json(directory/"complete.json")==dict(run_sha256=digest(directory/"run.json"),
            freeze_sha256=manifest["freeze_sha256"]),"Unfinished replay")
    result={k:digest(directory/k) for k in ("queues.json","jobs.json")}
    for name in ("rounds","slots","targets"):
        if name=="targets" and manifest["policy"]=="share":
            continue
        with gzip.open(directory/(name+".jsonl.gz"),"rb") as f:
            result[name]=sha256(f.read()).hexdigest()
    if manifest["policy"]=="balance":
        bridge=read_json(directory/"bridge.json")
        bridge.pop("host_allocation_wall_s")
        result["bridge"]=bridge
    return result


def repeat(base,arena):
    m.verify(base,arena)
    sha=digest(base/"freeze.json")
    (base/"logs").mkdir(exist_ok=True)
    comparisons=[]
    for arm in ("share_fifo","joint_short"):
        c=m.Cell("balanced",4601,arm)
        expected=signatures(m.folder(base,c))
        with TemporaryDirectory(dir=base/"logs") as tmp:
            dest=Path(tmp)
            (dest/"levels").mkdir()
            shutil.copyfile(base/"freeze.json",dest/"freeze.json")
            shutil.copyfile(m.level_path(base,c),m.level_path(dest,c))
            subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("task4_5_run.py")),
                            "one","--base",str(dest),"--arena",str(arena),"--scenario",c.scenario,
                            "--policy",arm,"--seed",str(c.seed),"--sha",sha],
                           env=environment(),check=True)
            require(signatures(m.folder(dest,c))==expected,"Different replay "+arm)
        moves=len(expected.pop("bridge",{}).get("moves",[]))
        comparisons.append(dict(policy=arm,seed=c.seed,scenario=c.scenario,moves=moves,matched=expected))
    write_json(base/"repeat.json",dict(replayed=comparisons,freeze_sha256=sha,script_sha256=digest(Path(__file__))))
    print("Matched trajectories",len(comparisons))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=m.BASE)
    parser.add_argument("--arena",type=Path,default=m.ARENA)
    args=parser.parse_args()
    repeat(args.base.resolve(),args.arena.resolve())
