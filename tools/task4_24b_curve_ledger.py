"""Portable verification of response-curve comparisons from each job's completion clock."""
import argparse
from collections import defaultdict
import csv
import gzip
from io import StringIO
import json
from math import isclose
from task4_24d_stats import encode,points,KEYS,draws,metrics,clocks,job_fields,signature,ci,gain,require,digest,D
from task4_14_stats import INPUTS,OUTCOMES

BASE=D.with_name("task4_24b_response")
KEY=("scene","seed","arm")
SCENES=("w90-quad-250","w90-quad-125")
ARMS=("Joint","S0","SRTF-Tune")
SEEDS=range(53101,53109)


def read(f):
    with f.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream,strict=True))


def collect(runs):
    stamp=digest(BASE/"response.json")
    rows=[]
    for t,r in runs.items():
        path=BASE/"runs"/f"{t[0]}_B_{t[1]}_{t[2]}"
        meta=json.loads((path/"complete.json").read_bytes())
        require(digest(path/"complete.json")==r["receipt"] and meta["protocol_sha256"]==stamp
                and digest(path/"jobs.json")==meta["files"]["jobs.json"],str(t))
        jobs=json.loads((path/"jobs.json").read_bytes())
        for j in sorted(jobs,key=lambda x:x["job"]):
            rows.append(dict(**dict(zip(KEY,t)),**{k:j[k] for k in (*INPUTS,*OUTCOMES)}))
    return encode(rows)


def verify(runs,raw):
    ref={(r["scene"],int(r["seed"]),r["arm"]):r["inputs"]
         for r in read(BASE.with_name("task4_24a")/"sources.csv")}
    blocks=defaultdict(list)
    for r in csv.DictReader(StringIO(raw.decode("utf8")),strict=True):
        blocks[r["scene"],int(r["seed"]),r["arm"]].append(job_fields(r))
    require(blocks.keys()==runs.keys()=={(sc,s,a) for sc in SCENES for s in SEEDS for a in ARMS},"Matrix")
    samples=[tuple(range(8)),*draws(8)]
    for t,rr in runs.items():
        jobs=blocks[t]
        require(len(jobs)==320 and len(set(j["job"] for j in jobs))==320 and
                signature(jobs)==rr["signature"]==ref[t],"Paired identities")
        block=[clocks(j) for j in jobs]
        require(all(float(rr[k+"_s"])==v for k,v in metrics(dict(enumerate(block))).items())
                and sum(j-q for j,q,_ in block)==300*int(rr["job_rounds"]),"Run clocks")
        blocks[t]=block
    dist={(sc,a):points([blocks[sc,s,a] for s in SEEDS],samples) for sc in SCENES for a in ARMS}
    comps=read(BASE/"summary.csv")
    require(len(comps)==4 and {(r["scene"],r["control"]) for r in comps}==
            {(sc,a) for sc in SCENES for a in ARMS[1:]},"Coverage")
    for r in comps:
        for k in KEYS:
            a,b=[dist[r["scene"],arm][k] for arm in ("Joint",r["control"])]
            delta=[gain(x,y) for x,y in zip(a,b,strict=True)]
            low,high=ci(delta[1:])
            for suffix,value in zip(("_joint_s","_control_s","_drop_pct","_lo","_hi"),(a[0],b[0],delta[0],low,high)):
                require(isclose(float(r[k+suffix]),value,abs_tol=1e-10),"Summary drift")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    table=read(BASE/"runs.csv")
    runs={(r["scene"],int(r["seed"]),r["arm"]):r for r in table}
    require(len(table)==len(runs)==48,"Missing runs")
    ledger=BASE/"jobs.csv.gz"
    data=gzip.decompress(ledger.read_bytes()) if args.check else collect(runs)
    verify(runs,data)
    if not args.check:
        ledger.write_bytes(gzip.compress(data,mtime=0))
    print("Verified 48 runs, 15360 job outcomes, all 4 curve comparisons")
