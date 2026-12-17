"""Post-hoc paired changes of percentage reductions as beta falls from 1/4 to 1/8."""
import argparse
import csv
from collections import defaultdict
from math import isclose
from task4_24d_stats import D,SCENES,SEEDS,KEYS,table,points,job_fields,signature,clocks,draws,gain,ci,encode,require

CONTROLS=("S0","SRTF-Tune","Fixed","Sia-MIP","AFS-Host")


def paired():
    with (D/"comparisons.csv").open(encoding="utf8",newline="") as f:
        ref={(r["scene"],r["control"]):r for r in csv.DictReader(f)}
    data=defaultdict(list)
    for row in table("jobs.csv.gz"):
        if row["arm"] in CONTROLS+("Joint",):
            data[row["scene"],row["arm"],int(row["seed"])].append(job_fields(row))
    sig={}
    panel={}
    samples=[tuple(range(8)),*draws(8)]
    for sc in SCENES:
        for a in CONTROLS+("Joint",):
            blocks=[]
            for s in SEEDS:
                jobs=sorted(data[sc,a,s],key=lambda r:r["job"])
                k=signature(jobs)
                require(len(jobs)==320 and k==sig.setdefault(s,k),"Not paired across CPU settings")
                blocks.append([clocks(r) for r in jobs])
            panel[sc,a]=points(blocks,samples)
    out=[]
    for a in CONTROLS:
        for metric in KEYS:
            first,second=([gain(x,y) for x,y in zip(panel[sc,"Joint"][metric],panel[sc,a][metric],strict=True)]
                          for sc in SCENES)
            for sc,ptr in zip(SCENES,(first,second)):
                require(isclose(ptr[0],float(ref[sc,a][metric+"_drop_pct"]),abs_tol=1e-9),"Changed point")
            diff=[y-x for x,y in zip(first,second,strict=True)]
            lo,hi=ci(diff[1:])
            out.append(dict(control=a,metric=metric,beta250_drop_pct=first[0],beta125_drop_pct=second[0],
                            delta_pp=diff[0],ci025_pp=lo,ci975_pp=hi,windows=8))
    return encode(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    target=D/"budget_contrast.csv"
    artifact=paired()
    if a.check:
        require(target.read_bytes()==artifact,"Budget contrast drift")
    else:
        target.write_bytes(artifact)
    print("Paired 8 full windows across two CPU budgets. 5 controls, 4 metrics.")
