"""Factorial effects of joint scheduling and two queue changes. Positive means shorter JCT."""
import argparse
from collections import defaultdict
import csv
from math import factorial
from pathlib import Path
import numpy as np

from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_3_load import write_csv
import task4_3_analysis as old
import task4_4_matrix as m

FACTORS = {4:"resource",2:"arrival",1:"restart"}
EXTRA = ("arrival_batches","reordered_batches","cpu_changed_job_rounds","ram_changed_job_rounds",
         "first_type_changes","running_type_changes","resume_type_changes","preview_candidates",
         "preview_node_plans","nominal_previews","nominal_layouts","pair_trials","slot_job_rounds")


def edges():
    for bit in FACTORS:
        for i in range(8):
            if not i & bit:
                yield m.A[i | bit],m.A[i]


def comparisons():
    pairs = [(p,"share") for p in (*m.A[1:],*m.B)]
    pairs += list(edges()) + [("priority",b) for b in (*m.B,"resource","order_only","arrival")]
    pairs += [("no_cache","no_host"),("no_cpu","no_host"),("no_host","both")]
    return list(dict.fromkeys(pairs))


def shapley(means):
    """Mean of the marginal change over all orders, using paired means on every draw."""
    require(set(m.A)<=means.keys(),"Missing factorial cell")
    parts={}
    for bit,name in FACTORS.items():
        terms=[]
        for i in range(8):
            if i & bit:
                continue
            k=i.bit_count()
            weight=factorial(k)*factorial(2-k)/6
            terms.append(weight*(means[m.A[i]]-means[m.A[i|bit]]))
        parts[name]=sum(terms)
    require(np.allclose(sum(parts.values()),means["share"]-means["priority"],rtol=0,atol=1e-8),
            "Inconsistent decomposition")
    return parts


def contribution(samples,n):
    # Drop individual-window point estimates, retaining pooled followed by bootstrap means.
    means={k:np.r_[x["mean_jct"][0],x["mean_jct"][n+1:]] for k,x in samples.items()}
    rows=[]
    for name,values in shapley(means).items():
        row=dict(factor=name)
        old.estimate(row,"saved_s",values)
        old.estimate(row,"contribution_pp",100*values/means["share"])
        rows.append(row)
    return rows


def load(base,plan):
    audit=read_json(base/"audit.json")
    require(audit["complete_matrix"] and audit["freeze_sha256"]==digest(base/"freeze.json")
            and audit["addendum_sha256"]==digest(base/"addendum.json") and
            digest(base/"audit.csv")==audit["csv_sha256"] and not audit["budget_violations"] and
            not audit["rate_mismatches"] and audit["auditors"]==m.code(audit["auditors"]),
            "Need complete current audit")
    with (base/"audit.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    records={r["run"]:r for r in rows}
    require(len(records)==len(rows)==audit["runs"]==plan["cells"]==112 and
            records.keys()==audit["files"].keys(),"Wrong coverage")
    runs,clocks,details={},{},{}
    for c in m.cells(plan):
        key=c.policy,c.seed
        path=m.folder(base,c)
        info=details[key]=records[path.name]
        pins=audit["files"][path.name]
        require(set(m.old.FILES)<=pins.keys() and all(digest(path/k)==v for k,v in pins.items()),
                "Changed replay "+path.name)
        run=runs[key]=load_run(path)
        require(run.manifest.get("variant",run.manifest["policy"])==c.policy and
                all(info[k]==str(v) for k,v in c._asdict().items()) and
                len(run.jobs)==plan["jobs"]==int(info["jobs"]) and run.manifest["seed"]==c.seed,
                "Policy or seed mismatch")
        clocks[key]=old.timing(path,run,info,pins)
        check_pair(run,runs["share",c.seed])
        require(run.manifest["labels_sha256"]==runs["share",c.seed].manifest["labels_sha256"],"Labels")
    require(audit["jobs"]==sum(len(r.jobs) for r in runs.values()) and
            audit["rounds"]==sum(r.metrics["rounds"] for r in runs.values()),"Wrong ledger totals")
    return runs,clocks,details


def summarize(plan,runs,clocks,details):
    w=old.weights(len(plan["seeds"]))
    seeds=plan["seeds"]
    blocks,samples={},{}
    tables=defaultdict(list)
    for p in plan["policies"]:
        blocks[p]=[old.pack(runs[p,s]) for s in seeds]
        sample=samples[p]=old.sample(blocks[p],w)
        for index,s in enumerate(seeds,1):
            run=runs[p,s]
            tables["runs"].append(dict(policy=p,seed=s,run=run.name,jobs=len(run.jobs),
                **{k+"_s":float(v[index]) for k,v in sample.items()},**old.overhead([clocks[p,s]])))
        fields={k:sum(int(details[p,s].get(k) or 0) for s in seeds) for k in EXTRA}
        tables["actions"].append(dict(policy=p,**fields,**old.overhead([clocks[p,s] for s in seeds])))
    for new,ref in comparisons():
        row,windows=old.contrast(dict(policy=new,control=ref),seeds,blocks[new],blocks[ref],
                                 samples[new],samples[ref])
        tables["summary"].append(row)
        tables["pairs"].extend(windows)
    tables["shapley"]=contribution(samples,len(seeds))
    lookup={(r["policy"],r["control"]):r for r in tables["summary"]}
    for p in plan["policies"]:
        arm=dict(policy=p,resource=int(m.flags(p)[0]),arrival=int(m.flags(p)[1]),restart=int(m.flags(p)[2]))
        arm.update({k+"_min":v[0]/60 for k,v in samples[p].items()})
        full=lookup.get((p,"share"))
        for k in ("gain_pct","lo95","hi95","wins"):
            arm[k]=full[k] if full else None
        tables["arms"].append(arm)
    for p,ref in edges():
        a,b=m.A.index(p),m.A.index(ref)
        r=lookup[p,ref]
        tables["effects"].append(dict(factor=FACTORS[a^b],policy=p,control=ref,
            **{k:r[k] for k in ("saved_s","gain_pct","lo95","hi95","wins","mean_jct_ties",
                "mean_queue_saved_s","mean_run_saved_s","submission_saved_s","drain_saved_s")}))
    return tables


def main(base,arena):
    plan=m.verify(base,arena)
    tables=summarize(plan,*load(base,plan))
    hashes={}
    for key,rows in tables.items():
        path=base/(key+".csv")
        write_csv(path,rows)
        hashes[path.name]=digest(path)
    write_json(base/"analysis.json",dict(design="post-hoc paired 2^3 and six one-at-a-time ablations",
        freeze_sha256=digest(base/"freeze.json"),addendum_sha256=digest(base/"addendum.json"),
        audit_sha256=digest(base/"audit.json"),output_sha256=hashes,comparisons=comparisons(),
        modules=m.code(("task4_4_analysis","task4_3_analysis","task3_1_analysis","task3_6_analysis",
                        "task3_3_analysis")),seeds=plan["seeds"],draws=5000,random_seed=3301,
        gain="100*(control-policy)/control with all jobs included until drain",
        contribution="Shapley using all six orders, in seconds or percentage points against Share. "
        "Only the three factorial effects sum to the total. B marginal contrasts are nonadditive."))
    for r in tables["summary"]:
        print(r["policy"],r["control"],"%.3f [%.3f, %.3f]"%(r["gain_pct"],r["lo95"],r["hi95"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    a=p.parse_args()
    main(a.base.resolve(),a.arena.resolve())
