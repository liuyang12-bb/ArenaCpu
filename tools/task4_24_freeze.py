"""Unify effect sizes and verify lineage across the four experiments. Standard library only."""
from collections import Counter,defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
import argparse
import csv
import gzip
import io
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/task4_24"
A,B,C,D,R=[OUT.with_name("task4_24"+suffix) for suffix in ("a","b","c","d","b_response")]
METRICS=("mean_jct","p95_jct","mean_queue","mean_initial_wait")


def check(cond,why):
    if not cond:
        raise ValueError(why)


def sig(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def read(path):
    with path.open("r",encoding="utf8",newline="") as f:
        return list(csv.DictReader(f,strict=True))


def csv_bytes(rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


def verify():
    scripts={}
    for folder in (A,C,D,R):
        spec=load(folder/("plan.json" if folder==R else "protocol.json"))
        modules=spec.get("modules") or spec["code"]
        for k,v in modules.items():
            check(v==scripts.setdefault(k,v)==sig(ROOT/"tools"/(k+".py")),k)
        if folder==R:
            continue
        audit=load(folder/"audit.json")
        check(audit["verified"] and sig(folder/"protocol.json")==
              (audit.get("protocol_sha256") or audit.get("protocol")),folder)
        for k,v in audit["uncompressed_sha256"].items():
            raw=(folder/k).read_bytes()
            check(sha256(gzip.decompress(raw) if k.endswith(".gz") else raw).hexdigest()==v,k)
    snapshots=load(C/"stats.json")
    check(snapshots["verified"] and all(sig(C/k)==v for k,v in snapshots["tables"].items()),"C drift")
    m=load(B/"audit.json")
    receipt=load(B/"measure/complete.json")
    check(m["trials"]==receipt["count"]==72 and m["readers"]==288 and
          m["measure_receipt"]==sig(B/"measure/complete.json") and
          receipt["plan"]==sig(B/"measure/plan.json") and receipt["trials"]==sig(B/"measure/trials.jsonl")
          and all(sig(B/k)==v for k,v in m["sha256"].items()),"B drift")
    extra=load(R/"response.json")
    check(extra["plan"]==sig(R/"plan.json") and extra["input"]==sig(B/"summary.csv"),"Curve drift")
    source,abl,test=read(A/"sources.csv"),read(C/"runs.csv"),read(D/"runs.csv")
    check((len(source),len(abl),len(test))==(280,168,128),"Matrix")
    same={}
    old={}
    joint={}
    for run in source:
        k=run["scene"],run["seed"]
        check(run["inputs"]==old.setdefault(k,run["inputs"]),"Unpaired primary")
        if run["arm"]=="Joint":
            joint[k]=run["complete_sha256"]
    for run in abl:
        k=run["scene"],run["seed"]
        check(run["inputs"]==old[k],"A/C inputs")
        if run["arm"]=="Joint":
            check(joint[k]==run["complete_sha256"],"A/C Joint")
            same[k]=joint[k]
    check(len(same)==24 and len(old)==40,"Shared inputs")
    new={}
    for run in test:
        k=run["seed"]
        check(run["inputs"] not in old.values() and run["inputs"]==new.setdefault(k,run["inputs"]),"D pairing")
    check(len(new)==len(set(new.values()))==8 and set(new)==set(map(str,range(62401,62409))),"New seeds")
    sizes=Counter(record["complete_sha256"] for record in source+abl+test)
    check(len(sizes)==552 and sorted(v for v in sizes.values() if v>1)==[2]*24,"Unexpected overlap")
    if extra["trigger"]:
        replay=read(R/"runs.csv")
        check(len(replay)==48 and all(r["signature"]==old[r["scene"],r["seed"]] for r in replay),"R pairing")
        check((R/"jobs.csv.gz").is_file(),"Missing response outcomes")
        sizes.update(r["receipt"] for r in replay)
        check(len(sizes)==600,"Curve overlap")
    return dict(policy_sha256={k:scripts[k] for k in ("task4_15_policy","task4_22_srtf")},
                dependency_count=len(scripts),A=280,B_trials=m["trials"],B_readers=m["readers"],C=168,D=128,
                shared_A_C=24,new_D_windows=len(new),response=48 if extra["trigger"] else 0,
                distinct_simulation_receipts=len(sizes),job_outcomes=320*len(sizes),
                new_runs=32+64+128+(48 if extra["trigger"] else 0),historical_runs=328)


def effects(response):
    scenes={r["scene"]:r["workload"] for r in read(A/"sources.csv")}
    intervals={(r["scene"],r["control"],r["metric"]):r for r in read(A/"intervals.csv")}
    comparisons=[]
    for folder,stage,filename,n in [(A,"main","summary",30),(C,"ablation","summary",21),
                                    (D,"new_windows","comparisons",14),(R,"response","summary",4)]:
        if folder==R and not response:
            continue
        rows=read(folder/(filename+".csv"))
        check(len(rows)==n,stage)
        for row in rows:
            x=dict(panel=stage,workload=scenes[row["scene"]],arm=row.get("arm","Joint"),
                   control=row["control"],contrast=row.get("contrast",""),windows=8,jobs_per_arm=2560)
            for m in METRICS:
                if folder in (D,R):
                    low,high,left,right=m+"_lo",m+"_hi",m+"_joint_s",m+"_control_s"
                else:
                    low,high,left,right=m+"_ci025",m+"_ci975","arm_"+m+"_s","control_"+m+"_s"
                a,b=float(row[left]),float(row[right])
                drop=float(row[m+"_drop_pct"])
                zeros=0
                if row[low] and row[high]:
                    lo,hi=float(row[low]),float(row[high])
                    check(lo<=hi,str(x)+m)
                else:
                    # Some raw Philly windows see no queuing at all. Never impute a ratio.
                    check(folder==A and row[low]==row[high]=="" and x["workload"]=="W4"
                          and m in ("mean_queue","mean_initial_wait"),"Unexpected missing interval")
                    zeros=int(intervals[row["scene"],row["control"],m]["zero_control_draws"])
                    check(zeros>0,"Unsubstantiated missing interval")
                    lo=hi=None
                check(min(a,b)>0 and isclose(drop,100*(b-a)/b,abs_tol=1e-8),str(x)+m)
                x.update({m+"_arm_s":a,m+"_control_s":b,m+"_saved_s":b-a,m+"_drop_pct":drop,
                          m+"_lo":lo,m+"_hi":hi,m+"_zero_control_draws":zeros})
            x["mean_active_saved_s"]=x["mean_jct_saved_s"]-x["mean_queue_saved_s"]
            x["mean_resume_saved_s"]=x["mean_queue_saved_s"]-x["mean_initial_wait_saved_s"]
            comparisons.append(x)
    return comparisons


def by_model():
    """Accounting identity, not a causal attribution. Each strategy sees the same job list."""
    groups=defaultdict(dict)
    result=[]
    for folder,stage in ((A,"main"),(D,"new_windows")):
        with gzip.open(folder/"jobs.csv.gz","rt",encoding="utf8",newline="") as f:
            for r in csv.DictReader(f,strict=True):
                k=(stage,r["scene"],r["arm"])
                key=(int(r["seed"]),r["job"],r["model_key"])
                check(key not in groups[k],"Duplicated observation")
                groups[k][key]=(int(r["jct_s"]),int(r["queue_s"]))
    panels=read(A/"summary.csv")+read(D/"comparisons.csv")
    for rec in panels:
        stage="main" if "workload" in rec else "new_windows"
        sc,arm=rec["scene"],rec["control"]
        ref,alt=groups[stage,sc,arm],groups[stage,sc,"Joint"]
        check(ref.keys()==alt.keys() and len(ref)==2560,"Missing jobs")
        total=0
        for model in sorted({key[2] for key in ref}):
            ids=[key for key in ref if key[2]==model]
            n=len(ids)
            row=dict(panel=stage,scene=sc,control=arm,model=model,jobs=n)
            for idx,field in enumerate(("mean_jct","p95_jct","mean_queue")):
                def stat(values):
                    series=sorted(values[k][int(idx==2)] for k in ids)
                    return series[(95*n+99)//100-1] if idx==1 else sum(series)/n
                x,y=stat(alt),stat(ref)
                row.update({field+"_joint_s":x,field+"_control_s":y,
                            field+"_drop_pct":100*(y-x)/y if y else None})
                if idx==0:
                    row["contribution_to_cluster_mean_saved_s"]=(y-x)*n/len(ref)
                    total+=row["contribution_to_cluster_mean_saved_s"]
            result.append(row)
        m=sum(v[0] for v in ref.values())/len(ref)
        check(isclose(100*total/m,float(rec["mean_jct_drop_pct"]),abs_tol=1e-8),"Decomposition")
    check(len(result)==132,"Model coverage")
    return result


def inventory():
    paths=set((ROOT/"tools").glob("task4_24*.py"))|set((ROOT/"docs").glob("task4_24*.md"))
    for folder in (A,B,C,D,R,OUT):
        paths.update(f for f in folder.iterdir() if f.is_file() and
                     f.name!="manifest.json" and f.suffix in (".json",".jsonl",".csv",".gz",".svg",".png",".pdf"))
    for sub in (B/"measure",D/"inputs"):
        paths.update(f for f in sub.rglob("*") if f.is_file())
    for name in ("main","confirm","cpu"):
        for ext in (".png",".pdf"):
            check((OUT/(name+ext)).is_file(),name+ext)
    for tag in ("a","b","c","d","_report","_reproduction"):
        check((ROOT/"docs"/("task4_24"+tag+".md")).is_file(),tag)
    return {p.relative_to(ROOT).as_posix():sig(p) for p in sorted(paths)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    def save(filename,payload):
        if args.check:
            check((OUT/filename).read_bytes()==payload,filename+" has changed")
        else:
            (OUT/filename).write_bytes(payload)
    counts=verify()
    rows=effects(counts["response"])
    save("effects.csv",csv_bytes(rows))
    save("models.csv",csv_bytes(by_model()))
    hashes=inventory()
    report=dict(**counts,comparisons=len(rows),files=hashes)
    save("manifest.json",(json.dumps(report,indent=2)+"\n").encode())
    print(counts,len(rows),"comparisons",len(hashes),"artifacts")
