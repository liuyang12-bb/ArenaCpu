"""Precommit and test an independent service curve. No scheduler sees the fitted speeds in advance.

Measure response at the CPU share that the unmodified controller actually grants.
Only the execution clock changes. All forecasts, GPU/AP choices, CPU and cache
decisions still call the frozen implementation. Newly observed progress feeds back.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import lru_cache
import gzip
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT,digest,read_json,write_json
from task3_1_audit import require
from task4_5_run import environment
from task4_7_matrix import code
from task4_11_verify import readers
from task4_22_arena import SOURCES,name
import task4_15_policy as policy
import task4_22_srtf as syn

BASE=ROOT/"results/task4_24b_response"
MEASURE=ROOT/"results/task4_24b"
PLAN=BASE/"plan.json"
SCENES=("w90-quad-250","w90-quad-125")
ARMS=("Joint","S0","SRTF-Tune")
SEEDS=tuple(range(53101,53109))
CASES=[[sc,"B",s,a] for a in ARMS for s in SEEDS for sc in SCENES]
LEVELS=(8,6,4,3,2,1)


def design():
    frozen=read_json(syn.FROZEN)
    require(frozen==syn.design() and policy.SWITCHES["Joint"]=="GQHCA","Baseline drift")
    return dict(stage="task4_24b_response",cells=CASES,previous=digest(syn.FROZEN),
                code=code(sorted(set(frozen["code"])|{"task4_24b_curve","task4_24b_measure","task4_24b_analyze"})),
                rule="Run W1/W2 under measured service if any primary pipe at 4 or 8 readers has >15% median "
                     "absolute percentage prediction error against either the frozen or same-block solo clock.",
                used_pipes=["augmix","online","tokens"],threshold=15,trigger_levels=[4,8],
                service="Interpolate absolute median per-reader rates at nominal shares 1/k, origin=0. "
                        "Above one interpolate to original two-core endpoint. No change to forecasts.",
                comparison="Matched pooled JCT, P95, cumulative and initial wait vs S0 and SRTF-Tune",
                bootstrap=dict(seed=3301,samples=5000,unit="paired windows"))


def freeze(prepare=False):
    spec=design()
    if not PLAN.exists():
        require(prepare,"Run --prepare before measurement")
        require(not (MEASURE/"summary.csv").exists(),"Plan postdates data")
        BASE.mkdir(exist_ok=True,parents=True)
        write_json(PLAN,spec)
    require(read_json(PLAN)==spec,"Plan drift")
    if prepare:
        print("Frozen",digest(PLAN))
        return
    audit=read_json(MEASURE/"audit.json")
    require(audit["trials"]==72 and audit["readers"]==288 and
            audit["sha256"]["summary.csv"]==digest(MEASURE/"summary.csv"),"Incomplete measurements")
    with (MEASURE/"summary.csv").open(encoding="utf8",newline="") as f:
        rows={(r["pipe"],int(r["k"])):r for r in csv.DictReader(f)}
    trigger=[dict(pipe=p,k=k,field=field,ape=float(rows[p,k][field]))
             for p in spec["used_pipes"] for k in spec["trigger_levels"]
             for field in ("ape_model_pct","ape_local_pct") if float(rows[p,k][field])>spec["threshold"]]
    curve={p:[[0,0]]+[[1/k,float(rows[p,k]["per_reader_rate"])] for k in LEVELS] for p in spec["used_pipes"]}
    case=dict(plan=digest(PLAN),input=digest(MEASURE/"summary.csv"),trigger=trigger,curve=curve)
    filename=BASE/"response.json"
    if not filename.exists():
        write_json(filename,case)
    require(read_json(filename)==case,"Changed measured curve")
    return case,digest(filename)


def interpolate(points,b):
    for (x,y),(right,z) in zip(points,points[1:]):
        if x<=b<=right:
            return y+(z-y)*(b-x)/(right-x)
    raise ValueError("Share outside response domain")


def actual(curve,clock,ratio,choice,alloc):
    if not choice.pipe:
        return choice
    pipe=choice.pipe
    hosts=len(alloc)
    width=alloc[0][1]
    counts,div=readers("ends",choice.ap,hosts,width)
    one,two=clock[pipe]
    pts=curve[pipe]+([[2,two]] if two is not None else [])
    measured=[]
    expected=[]
    for cnt,(_,w,c,_) in zip(counts,sorted(alloc),strict=True):
        require(w==width,"nonuniform layout")
        if not cnt:
            continue
        b=min(c*ratio,cnt,1 if two is None else 2)
        original=b*one if b<=1 else one+(two-one)*(b-1)
        expected.append(original*div/cnt)
        measured.append(interpolate(pts,b)*div/cnt)
    require(isclose(min(expected),choice.limit,rel_tol=1e-9),"Different reader rule")
    cap=min(measured)
    return choice._replace(speed=min(choice.gpu*choice.fraction,cap),limit=cap)


def adapter(original,curve):
    def assign(self,shapes,commit):
        selected=original(self,shapes,commit)
        if not commit or not selected:
            return selected
        return {uid:(actual(curve,self.model.clock,self.model.ratio,choice,alloc),alloc,dk)
                for uid,(choice,alloc,dk) in selected.items()}
    return assign


def run(c,info,stamp):
    arm=c[-1]
    if arm=="SRTF-Tune":
        with patch.object(syn,"BASE",BASE),patch.object(syn.Tuned,"assign",adapter(syn.Tuned.assign,info["curve"])):
            syn.run(c,stamp)
    else:
        with patch.object(policy.Conditional,"assign",adapter(policy.Conditional.assign,info["curve"])):
            policy.run(SOURCES[c[0]],BASE,c,stamp)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--index",type=int)
    p.add_argument("--stamp")
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.prepare:
        return freeze(True)
    if a.index is not None:
        plan=read_json(PLAN)
        require(plan["code"]==code(plan["code"]) and digest(BASE/"response.json")==a.stamp,"Curve drift")
        return run(CASES[a.index],read_json(BASE/"response.json"),a.stamp)
    info,stamp=freeze()
    print("Precommitted checks outside tolerance",info["trigger"],flush=True)
    if not info["trigger"]:
        return
    for sub in ("logs","runs"):
        (BASE/sub).mkdir(exist_ok=True)
    def one(i):
        c=CASES[i]
        d=BASE/"runs"/name(c)
        if not d.exists():
            require(not a.verify,"Missing response run")
            log=BASE/"logs"/(d.name+".log")
            with log.open("ab") as f:
                rc=subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                        "--index",str(i),"--stamp",stamp],env=environment(),stdout=f,stderr=subprocess.STDOUT)
            require(rc.returncode==0,d.name+" "+log.read_bytes()[-1800:].decode(errors="replace"))
        done=read_json(d/"complete.json")
        require(done["protocol_sha256"]==stamp and done["freeze_sha256"]==digest(SOURCES[c[0]]/"freeze.json")
                and all(digest(d/k)==v for k,v in done["files"].items()),d.name)
        return d.name
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        fs=[ex.submit(one,i) for i in range(len(CASES))]
        for i,f in enumerate(as_completed(fs),1):
            if f.exception():
                for other in fs:
                    other.cancel()
            print(i,f.result(),flush=True)


if __name__=="__main__":
    main()
