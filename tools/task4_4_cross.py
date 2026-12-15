"""Post-hoc diagnostic: isolate added cross-type pairs, retaining Arena HTC and our same-type growth."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import os
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require
from task3_1_analysis import load_run,check_pair
from task3_3_load import write_csv
import task4_3_analysis as stat
import task4_4_matrix as m
import task4_4_audit as audit
import task4_4_gpu as gpu
import task4_4_run as run
from task4_2_exchange import Matching

ARM="no_cross_pair"
CONTROLS=("priority","no_cross","no_transfer","share")


def restricted(original):
    def shortlist(self):
        # Only the new two-job candidate generator sees this flag. Restored
        # before any proposal is placed or a native job search resumes.
        require(not self.s.disable_htc,"Arena HTC must remain enabled")
        self.p.stats["same_type_lists"]+=1
        with patch.object(self.s,"disable_htc",True):
            original(self)
        require(not self.candidate or self.candidate[2]=="grow","Cross candidate")
    return shortlist


def install(mode):
    require(mode==ARM,"Wrong supplemental arm")
    stack=ExitStack()
    stack.enter_context(patch.object(Matching,"shortlist",restricted(Matching.shortlist)))
    return stack


def cell(seed,p=ARM):
    return m.Cell(30,3,6,seed,p)


def design(base):
    source=base.parent
    plan=m.verify(source,m.ARENA)
    verification=read_json(source/"verification.json")
    require(verification["verified"] and verification["inputs_sha256"]["audit.json"]==digest(source/"audit.json"),
            "Unverified main experiment")
    return dict(plan,policies=[ARM],cells=8,modules=plan["modules"]|m.code(("task4_4_cross",)),
                main_audit_sha256=digest(source/"audit.json"),post_hoc=True,
                change="Disable cross-type pairs only while enumerating Matching.shortlist. Keep native HTC.")


def verify(base):
    sha=digest(base/"freeze.json")
    require(read_json(base/"freeze.json")==design(base) and read_json(base/"addendum.json")==
            dict(freeze_sha256=sha,modules={},policies=[ARM],cells=8),"Supplement drift")


def execute(base,workers):
    if not (base/"freeze.json").exists():
        base.mkdir(exist_ok=True,parents=True)
        (base/".gitignore").write_bytes(b"/runs/\n")
        write_json(base/"freeze.json",design(base))
        write_json(base/"addendum.json",dict(freeze_sha256=digest(base/"freeze.json"),
                                           modules={},policies=[ARM],cells=8))
    verify(base)
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONPATH="",PYTHONNOUSERSITE="1",OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")
    def action(seed):
        path=m.folder(base,cell(seed))
        if path.exists():
            require((path/"complete.json").exists(),"Partial supplemental run")
            return
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"one","--base",str(base),
                        "--seed",str(seed)],env=env,check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(action,m.SEEDS))


def compare(base):
    verify(base)
    plan=read_json(base/"freeze.json")
    main=read_json(base.parent/"audit.json")
    rows,files,table,pairs=[],{},[],[]
    blocks={p:[] for p in (ARM,*CONTROLS)}
    for s in m.SEEDS:
        c=cell(s)
        path=m.folder(base,c)
        with patch.object(m,"B",m.B+(ARM,)):
            row,files[path.name]=audit.inspect(c,base,plan)
        require(row["same_type_lists"]>0 and row["running_type_changes"]>0 and
                row["pair_htc"]==row["pair_swap"]==0 and row["pair_grow"]==row["pair_commits"]>0 and
                read_json(path/"run.json")["ablation_sha256"]==digest(base/"addendum.json"),"Wrong pair filter")
        rows.append(row)
        trial=load_run(path)
        blocks[ARM].append(stat.pack(trial))
        for p in CONTROLS:
            directory=m.folder(base.parent,cell(s,p))
            require(all(digest(directory/k)==v for k,v in main["files"][directory.name].items()),"Control changed")
            ref=load_run(directory)
            check_pair(trial,ref)
            blocks[p].append(stat.pack(ref))
    w=stat.weights(8)
    samples={k:stat.sample(v,w) for k,v in blocks.items()}
    for p,q in (("priority",ARM),(ARM,"no_transfer"),(ARM,"no_cross"),(ARM,"share")):
        row,windows=stat.contrast(dict(policy=p,control=q),m.SEEDS,blocks[p],blocks[q],samples[p],samples[q])
        table.append(row)
        pairs.extend(windows)
        print(p,q,row["gain_pct"],row["lo95"],row["hi95"])
    fields=dict.fromkeys(k for row in rows for k in row)
    write_csv(base/"audit.csv",[fields|r for r in rows])
    write_csv(base/"summary.csv",table)
    write_csv(base/"pairs.csv",pairs)
    write_json(base/"audit.json",dict(post_hoc=True,runs=len(rows),jobs=sum(r["jobs"] for r in rows),
        rounds=sum(r["rounds"] for r in rows),files=files,freeze_sha256=digest(base/"freeze.json"),
        auditors=m.code(audit.MODULES),hashes={n:digest(base/n) for n in ("audit.csv","pairs.csv","summary.csv")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","one","compare"))
    p.add_argument("--workers",type=int,default=6,choices=range(1,9))
    p.add_argument("--base",type=Path,default=m.BASE/"cross_pair")
    p.add_argument("--seed",type=int,choices=m.SEEDS)
    a=p.parse_args()
    base=a.base.resolve()
    if a.action=="one":
        with patch.object(m,"B",m.B+(ARM,)),patch.object(gpu,"install",install):
            run.one(base,m.ARENA,cell(a.seed),digest(base/"freeze.json"),digest(base/"addendum.json"))
    else:
        if a.action=="run":
            execute(base,a.workers)
        compare(base)
