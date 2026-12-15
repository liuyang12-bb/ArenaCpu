"""Recompute Task 3.9 headline effects from submitted jobs and verify archived manifests."""
import argparse
from math import ceil, isclose
from pathlib import Path

from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task3_2_validate import code
import task3_9_matrix as m


def confirm(base,arena):
    plan=m.verify(base,arena)
    audit=read_json(base/"audit.json")
    analysis=read_json(base/"analysis.json")
    require(audit["complete_matrix"] and audit["runs"]==64 and audit["slot_runs"]==48
            and not audit["budget_violations"] and not audit["rate_mismatches"] and
            audit["csv_sha256"]==digest(base/"audit.csv") and
            audit["freeze_sha256"]==analysis["freeze_sha256"]==digest(base/"freeze.json") and
            analysis["audit_sha256"]==digest(base/"audit.json") and
            audit["control_audit_sha256"]==digest(base/"holdout/audit.json"),"Changed audit")
    for module,h in {**analysis["modules"],**audit["auditors"]}.items():
        require(code(module)==h,"Changed module "+module)
    for k,v in analysis["output_sha256"].items():
        require(digest(base/k)==v,"Changed table "+k)
    for name in ("wait","exposure"):
        result=read_json(base/(name+".json"))
        require(result["analysis_sha256"]==digest(base/"analysis.json") and
                result.get("source_sha256",result.get("code"))==code("task3_9_"+name),"Stale "+name)
    require(digest(base/"exposure.csv")==result["csv_sha256"],"Changed job-level details")
    ref=read_json(base/"holdout/audit.json")
    controls={r["run"]:r["artifact_sha256"] for r in ref["runs"]}
    paired={"share":{},"native":{}}
    for c in m.cells(plan["seeds"]):
        path=m.folder(base,c)
        for name,sha in audit["files"][path.name].items():
            require(digest(path/name)==sha,"Changed execution file "+path.name)
        if c.policy=="share":
            require(digest(path/"slots.jsonl.gz")==controls[path.name]["slots.jsonl.gz"],"Share slots")
        elif c.policy!="free":
            info=read_json(path/"run.json")
            for field,k in (("slots","slots.jsonl.gz"),("targets","targets.jsonl.gz"),("bridge","bridge.json")):
                require(digest(path/k)==info[field+"_sha256"],"Changed "+field)
        if c.mix==90 and c.policy in paired:
            paired[c.policy].update({(c.seed,j["job"]):j for j in read_json(path/"jobs.json")})
    a,b=paired["native"],paired["share"]
    require(a.keys()==b.keys() and len(a)==len(b)==1280,"Missing matched jobs")
    x=analysis["primary"]
    def measure(key,tail=False):
        def collect(jobs):
            values=sorted(j[key] for j in jobs.values())
            return values[ceil(len(values)*.95)-1] if tail else sum(values)/len(values)
        return collect(a),collect(b)
    for label,field,tail in (("mean_jct","jct_s",False),("p95_jct","jct_s",True),("mean_queue","queue_s",False)):
        y,z=measure(field,tail)
        require(isclose(y,x[label+"_s"]) and isclose(z,x["control_"+label+"_s"]) and
                isclose(100*(1-y/z),x[label+"_gain_pct"]),"Changed headline "+label)
    for pct in (10,50,100):
        require(sum(100*a[j]["jct_s"]>(100+pct)*b[j]["jct_s"] for j in a)==x[f"slower_over_{pct}pct"],
                "Changed job harm count")
    print(analysis["sample"],"checked 64 runs,",len(a),"primary pairs,",
          f'mean JCT reduction {x["mean_jct_gain_pct"]:.3f}%, lower CI {x["mean_jct_gain_pct_lo95"]:.3f}%,',
          "stable above 20%:",min(x["mean_jct_gain_pct"],x["mean_jct_gain_pct_lo95"])>20,
          "P95 and queue non-increase:",min(x["p95_jct_reduction_s"],x["mean_queue_reduction_s"])>=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    args=p.parse_args()
    for b in (args.base,args.base/"recheck"):
        confirm(b.resolve(),args.arena.resolve())
