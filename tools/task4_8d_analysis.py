"""Pure replay of paired loader traces and official Arena estimates. No model fitting."""
from collections import defaultdict
from pathlib import Path
from statistics import median
from math import isclose
from hashlib import sha256
import argparse
import io
import csv
import json
from task4_8d_catalog import rows, OPTIONS, check

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/task4_8d"
# Model/physical GPU topology, PP versus DP degree triple, samples per global update.
ANCHORS={
 "pair":("wide_resnet_500M_256","1_a100_1_n_2_d","211","121",256),
 "quad":("wide_resnet_500M_1024","2_a40_2_n_2_d","221","141",1024),
 "text":("moe_690M_256","2_a40_2_n_1_d","211","121",256),
}


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def med(r,key):
    return median(t[key] for t in r)


def series(src):
    raw=src/"trials.jsonl"
    stamp=json.loads((src/"complete.json").read_bytes())
    plan=json.loads((src/"plan.json").read_bytes())
    check(digest(raw)==stamp["log"] and digest(src/"plan.json")==stamp["plan"],"log hash")
    check(not plan["smoke"] and all(digest(ROOT/f)==h for f,h in plan["inputs"].items()),"input hash")
    records=[json.loads(x) for x in raw.read_text().splitlines()]
    check(len(records)==75==stamp["trials"] and [t["case"] for t in records]==plan["trials"],"trial plan")
    observed=defaultdict(set)
    for t in records:
        b,p,s,c,z,k=t["case"]
        data=t["rank_data"]
        n=t["n"]
        id_key=(b,s,"text" if s=="text" else p)
        observed[id_key].add(t["content"])
        check(n==ANCHORS[s][-1]*(4 if s=="text" else 1),"batch")
        check(isclose(t["rate"],n*1e9/(max(x["end"] for x in data)-t["start"])),"throughput")
        check(sum(x["reads"] for x in data)==n*(2 if k=="full" else 1),"work")
        check(len(t["peer_images"])==2*z and all(x>0 for x in t["peer_images"]),"peers")
        nodes=1 if s=="pair" else 2
        yield dict(shape=s,pipe=p,cores=c,peers=z,block=b,path=k,logical=n,host_sps=t["rate"],
                   cpu_ms=sum(x["cpu_ns"] for x in data)/1e6/n,
                   per_node="|".join(str(sum(x["reads"] for x in data if x["node"]==i)) for i in range(nodes)),
                   content=t["content"],peer_images=sum(t["peer_images"]))
    check(len(observed)==15 and all(len(x)==1 for x in observed.values()),"paired data")


def gpu_rates(shape):
    model,device,pp,dp,batch=ANCHORS[shape]
    gpu={}
    for r in rows("strict_candidates.csv"):
        if (r["model_key"],r["device_key"])!=(model,device):
            continue
        key=r["pp"]+r["dp"]+r["mp"]
        g=float(r["throughput_samples_per_s"])
        check(key not in gpu and r["source"]=="arena_estimate" and r["complete_degree_set"]=="True" and
              isclose(g*float(r["iteration_time_s"]),batch),"candidate record")
        gpu[key]=g
    check(set(gpu)==set(OPTIONS[int(dp[1])]) and max(gpu,key=gpu.get)==pp,"AP coverage")
    return gpu


def comparisons(entries):
    table=defaultdict(dict)
    speeds={s:gpu_rates(s) for s in ANCHORS}
    for r in entries:
        key=tuple(r[x] for x in ["shape","pipe","cores","peers","block"])
        check(r["path"] not in table[key],"duplicate")
        table[key][r["path"]]=r
    for (shape,pipe,c,z,b),m in sorted(table.items()):
        model,device,pp,dp,batch=ANCHORS[shape]
        gpu=speeds[shape]
        alt=max(v for k,v in gpu.items() if k not in (pp,dp))
        check(m.keys()==({"dp","label","full"} if shape=="pair" else
                         {"dp","label","spread"} if shape=="quad" else {"dp","full"}),"matched arms")
        for path in sorted(m.keys()-{"dp"}):
            # Changing rank order has no matched GPU estimate. Report only host rates for spread.
            if path=="spread":
                continue
            x,y=m[path],m["dp"]
            hpp,hdp=x["host_sps"],y["host_sps"]
            rpp,rdp=min(gpu[pp],hpp),min(gpu[dp],hdp)
            gain=100*(1-rpp/rdp)
            # Guard against timing variation: 10% faster PP supply and 10% slower DP supply.
            lo=min(gpu[dp],.9*hdp)
            hi=min(gpu[pp],1.1*hpp)
            yield dict(shape=shape,pipe=pipe,cores=c,peers=z,path=path,block=b,
                    model=model,device=device,pp=pp,dp=dp,pp_gpu=gpu[pp],dp_gpu=gpu[dp],
                    other_cap=alt,pp_host=hpp,dp_host=hdp,pp_effective=rpp,dp_effective=rdp,
                    pp_cpu_ms=x["cpu_ms"],dp_cpu_ms=y["cpu_ms"],cpu_ratio=x["cpu_ms"]/y["cpu_ms"],
                    reversal=int(rdp>rpp),certified=int(rdp>max(rpp,alt)),guard=int(lo>hi),
                    time_saving_pct=gain,ideal_time_dp=batch/rdp,ideal_time_pp=batch/rpp,
                    spread_sps=m["spread"]["host_sps"] if shape=="quad" else "",
                    spread_ratio=m["spread"]["host_sps"]/hpp if shape=="quad" else "")


def pooled(data):
    grouped=defaultdict(list)
    keys=["shape","pipe","cores","peers","path"]
    for r in data:
        grouped[tuple(r[k] for k in keys)].append(r)
    for key,part in sorted(grouped.items()):
        check(sorted(t["block"] for t in part)==[1,2,3],"complete paired blocks")
        r={k:part[0][k] for k in keys+["model","device","pp","dp","pp_gpu","dp_gpu","other_cap"]}
        for metric in ("pp_host","dp_host","pp_effective","dp_effective","pp_cpu_ms","dp_cpu_ms",
                       "cpu_ratio","time_saving_pct","spread_sps","spread_ratio"):
            r[metric]="" if part[0][metric]=="" else med(part,metric)
        for metric in ("reversal","certified","guard"):
            r[metric]=sum(t[metric] for t in part)
        scores=[t["time_saving_pct"] for t in part]
        r.update(low_pct=min(scores),high_pct=max(scores),blocks=len(part))
        yield r


def render(data):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return f.getvalue().encode()


def run(base,verify=False):
    data=list(series(base/"measure"))
    pairs=list(comparisons(data))
    agg=list(pooled(pairs))
    check(len(agg)==13 and len(pairs)==39,"matrix balance")
    dest=base/"analysis"
    if not verify:
        dest.mkdir(exist_ok=True,parents=True)
    files={n+".csv":render(v) for n,v in [("measurements",data),("pairs",pairs),("summary",agg)]}
    stamp=dict(records=len(data),pairs=len(pairs),settings=len(agg),reversals=sum(x["reversal"] for x in pairs),
         all_blocks=sum(x["reversal"]==3 for x in agg),guard_all=sum(x["guard"]==3 for x in agg),
         script=digest(Path(__file__)),raw=digest(base/"measure"/"complete.json"),
         catalog=digest(ROOT/"results/task4_8/catalog/strict_candidates.csv"),
         sha256={n:sha256(v).hexdigest() for n,v in files.items()})
    files["manifest.json"]=(json.dumps(stamp,indent=2)+"\n").encode()
    for n,buf in files.items():
        if verify:
            check((dest/n).read_bytes()==buf,n)
        else:
            (dest/n).write_bytes(buf)
    for r in agg:
        print(r["shape"],r["pipe"],r["cores"],r["peers"],r["path"],
              *(round(r[k],3) for k in ("pp_host","dp_host","cpu_ratio","time_saving_pct","low_pct","high_pct")),
              r["reversal"],r["certified"],r["guard"],r["spread_ratio"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    run(a.base,a.check)
