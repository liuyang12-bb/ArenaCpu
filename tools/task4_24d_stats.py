"""Window-paired confirmation. Read only the compact ledgers. Standard library."""
from collections import defaultdict
import argparse
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from task4_4_verify import ci, draws, series, require, digest
from task4_5_verify import clocks, metrics, gain, TIMES
from task4_14_stats import job_fields, signature

D=Path(__file__).resolve().parents[1]/"results/task4_24d"
SCENES=("w90-quad-250","w90-quad-125")
SEEDS=tuple(range(62401,62409))
ARMS=("S0","SRTF-Tune","Sia-MIP","Gavel-TP","AFS-L","AFS-Host","Fixed","Joint")
KEYS=("mean_jct","p95_jct","mean_queue","mean_initial_wait")


def encode(rows):
    f=StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def table(name):
    payload=(D/name).read_bytes()
    if name.endswith(".gz"):
        payload=gzip.decompress(payload)
    require(sha256(payload).hexdigest()==json.loads((D/"audit.json").read_bytes())["uncompressed_sha256"][name],name)
    return csv.DictReader(StringIO(payload.decode("utf8")),strict=True)


def points(blocks,indices):
    d=series(blocks,indices)
    first=[sum(t[2] for t in block) for block in blocks]
    d["mean_initial_wait"]=[sum(first[i] for i in idx)/(320*len(idx)) for idx in indices]
    return d


def build():
    audit=json.loads((D/"audit.json").read_bytes())
    plan=json.loads((D/"protocol.json").read_bytes())
    require(audit["protocol_sha256"]==digest(D/"protocol.json") and audit["verified"]
            and plan["seeds"]==list(SEEDS) and plan["group"]=="B" and len(plan["experiments"])==128
            and set(map(tuple,plan["experiments"]))=={(sc,"B",s,a) for sc in SCENES for a in ARMS for s in SEEDS},
            "Bad plan")
    key=lambda r:(r["scene"],int(r["seed"]),r["arm"])
    runs={key(r):r for r in table("runs.csv")}
    jobs=defaultdict(dict)
    for row in table("jobs.csv.gz"):
        j=job_fields(row)
        k=key(row)
        require(j["job"] not in jobs[k] and k in runs,"Duplicate or unpaired job")
        jobs[k][j["job"]]=j
    require(len(runs)==128 and jobs.keys()==runs.keys(),"Wrong run count")
    blocks={}
    allids={f"job_{i:03}" for i in range(1,321)}
    for k,b in jobs.items():
        sc,s,arm=k
        require(b.keys()==allids and signature(b.values())==runs[k]["inputs"]==audit["paired_inputs"][str(s)],
                "Input mismatch")
        blocks[k]={j:clocks(t) for j,t in b.items()}
        data=metrics(blocks[k])
        require(all(data[m]==float(runs[k][m+"_s"]) for m in data)
                and int(runs[k]["job_rounds"])*300==sum(j-q for j,q,_ in blocks[k].values()),"Invalid clocks")
    arms,comparisons,windows=[],[],[]
    samples=draws(8)
    for sc in SCENES:
        full,boot,by_seed={},{},{}
        for arm in ARMS:
            part=[blocks[sc,s,arm] for s in SEEDS]
            whole={(s,j):t for s,b in zip(SEEDS,part) for j,t in b.items()}
            full[arm]=metrics(whole)
            boot[arm]=points([list(b.values()) for b in part],samples)
            by_seed[arm]=[metrics(b) for b in part]
            def total(k):
                return sum(int(runs[sc,s,arm][k]) for s in SEEDS)
            arms.append(dict(scene=sc,arm=arm,jobs=len(whole),**{k+"_s":v for k,v in full[arm].items()},
                             gpu_allocated_pct=100*total("gpu_rounds")/(128*total("rounds")),
                             input_bound_pct=100*total("bound")/total("job_rounds"),
                             nondefault_decisions=total("nondefault"),
                             fallback_gpu_pct=100*total("fallback_gpu_rounds")/total("gpu_rounds")))
        for arm in ARMS[:-1]:
            main=dict(scene=sc,arm="Joint",control=arm,jobs=2560,windows=8)
            for i,s in enumerate(SEEDS):
                q=dict(scene=sc,seed=s,arm="Joint",control=arm)
                for metric in KEYS:
                    x,y=by_seed["Joint"][i][metric],by_seed[arm][i][metric]
                    q.update({metric+"_joint_s":x,metric+"_control_s":y,metric+"_drop_pct":gain(x,y)})
                windows.append(q)
            for metric in KEYS:
                x,y=full["Joint"][metric],full[arm][metric]
                lo,hi=ci([gain(a,b) for a,b in zip(boot["Joint"][metric],boot[arm][metric],strict=True)])
                main.update({metric+"_joint_s":x,metric+"_control_s":y,metric+"_drop_pct":gain(x,y),
                             metric+"_lo":lo,metric+"_hi":hi,metric+"_wins":sum(
                             a[metric]<b[metric] for a,b in zip(by_seed["Joint"],by_seed[arm]))})
            comparisons.append(main)
    require(len(windows)==112 and len(comparisons)==14,"Missing comparisons")
    return {"arms.csv":encode(arms),"comparisons.csv":encode(comparisons),"pairs.csv":encode(windows)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    for name,payload in build().items():
        if a.check:
            require((D/name).read_bytes()==payload,"Drift "+name)
        else:
            (D/name).write_bytes(payload)
    print("128 runs, 40960 outcomes, 112 paired windows over 14 comparisons")
