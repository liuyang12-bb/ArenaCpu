"""After selection, localize JCT changes by stage of the policy and ex ante size quartile."""
import argparse
import csv
from math import isclose
from pathlib import Path

from task2_8_prepare import digest,read_json,write_json
from task2_9_profiles import CATALOG
from task3_1_audit import require
from task3_3_audit import ORACLE
from task3_3_analysis import draws
from task3_3_load import write_csv
import task4_0_matrix as m


def size(j,rates,catalog):
    """Use only submission-time fields and the same nominal host ceiling as the policy."""
    one=max(r[0] for k,r in rates[j["model_key"]].items() if k.startswith("1_") and k.endswith("_1_n_1_d"))
    factor=catalog["templates"][j["template"]]["fractions"][catalog["cpu_per_gpu"].index(6)][0]
    return j["input_iter"]*j["batch"]/min(one,factor*j["k_samples_per_s"]/j["requested_gpus"])


def effect(pairs):
    # Each row holds policy and reference sums for one whole window.
    def gain(items):
        return 100*(1-sum(i[0] for i in items)/sum(i[1] for i in items))
    sample=sorted(gain([pairs[i] for i in d]) for d in draws(len(pairs)))
    return dict(gain_pct=gain(pairs),lo95=sample[124],hi95=sample[4874],wins=sum(a<b for a,b in pairs))


def diagnose(base):
    plan=read_json(base/"freeze.json")
    report=read_json(base/"analysis.json")
    audit=read_json(base/"audit.json")
    require(report["audit_sha256"]==digest(base/"audit.json") and audit["csv_sha256"]==digest(base/"audit.csv")
            and report["freeze_sha256"]==audit["freeze_sha256"]==digest(base/"freeze.json"),"Changed analysis")
    require(digest(CATALOG)==plan["oracle"]["catalog_sha256"] and
            digest(ORACLE/"gpu_rates.json")==plan["oracle"]["gpu_rates_sha256"],"Profile drift")
    rates,catalog=read_json(ORACLE/"gpu_rates.json"),read_json(CATALOG)
    with (base/"audit.csv").open(encoding="utf8") as f:
        details=list(csv.DictReader(f))
    steps,cohorts,actions=[],[],[]
    winner=plan["selection"]["winner"]
    for mix in plan["mixes"]:
        jobs={}
        buckets={}
        for s in plan["seeds"]:
            for p in plan["policies"]:
                path=m.folder(base,m.Cell(mix,3,6,s,p))
                require(digest(path/"jobs.json")==audit["files"][path.name]["jobs.json"],"Stale jobs")
                jobs[s,p]={j["job"]:j for j in read_json(path/"jobs.json")}
            first=jobs[s,"share"]
            order=sorted(first,key=lambda j:(size(first[j],rates,catalog),j))
            require(len(order)%4==0,"Unequal quartiles")
            for i,j in enumerate(order):
                buckets[s,j]=1+4*i//len(order)
        def total(s,p):
            return sum(j["jct_s"] for j in jobs[s,p].values())
        for ref,p in zip(plan["policies"],plan["policies"][1:]):
            pairs=[(total(s,p),total(s,ref)) for s in plan["seeds"]]
            saved=sum(y-x for x,y in pairs)
            steps.append(dict(mix=mix,policy=p,control=ref,**effect(pairs),saved_s=saved/len(buckets),
                              share_pp=100*saved/sum(total(s,"share") for s in plan["seeds"])))
        if plan["stage"]!="dev":
            for ref in ("share","native"):
                den=sum(total(s,ref) for s in plan["seeds"])
                contribution=0.
                for q in range(1,5):
                    keys=[(s,j) for (s,j),v in buckets.items() if v==q]
                    def avg(p,k):
                        return sum(jobs[s,p][j][k] for s,j in keys)/len(keys)
                    a,b=avg(winner,"jct_s"),avg(ref,"jct_s")
                    wait=avg(ref,"queue_s")-avg(winner,"queue_s")
                    pp=100*(b-a)*len(keys)/den
                    contribution+=pp
                    cohorts.append(dict(mix=mix,policy=winner,control=ref,quartile=q,jobs=len(keys),
                                        mean_jct_s=a,control_mean_jct_s=b,gain_pct=100*(1-a/b),
                                        queue_saved_s=wait,run_saved_s=b-a-wait,contribution_pp=pp))
                require(isclose(contribution,100*(1-sum(total(s,winner) for s in plan["seeds"])/den),
                                abs_tol=1e-8),"Quartile accounting mismatch")
        for p in plan["policies"]:
            group=[x for x in details if x["policy"]==p and int(x["mix"])==mix]
            require(len(group)==len(plan["seeds"]),"Wrong audit slice")
            names=("slot_charge_s","slot_reconfig_s","slot_reconfigs","slot_swap_skips","slot_decisions",
                   "cpu_changed_job_rounds","ram_changed_job_rounds","slot_job_rounds",
                   "positive_gpu_trials","nonproductive_trials","preview_candidates","preview_node_plans",
                   "arrival_batches","reordered_batches","first_proposals","first_accepted","fit_multiple",
                   "fit_changed","targets","hits","fallback_gpu_rounds","slot_gpu_rounds","unrated_trials",
                   "unsupported_candidates","rounds")
            sums={k:sum(int(x.get(k) or 0) for x in group) for k in names}
            wall=sum(float(x["scheduler_s"])+float(x.get("host_allocation_wall_s") or 0) for x in group)
            actions.append(dict(mix=mix,policy=p,**sums,mean_scheduler_and_quota_ms=1000*wall/sums["rounds"],
                                fallback_pct=100*sums["fallback_gpu_rounds"]/sums["slot_gpu_rounds"]))
    files={}
    for key,rows in (("increments",steps),("sizes",cohorts),("actions",actions)):
        if rows:
            path=base/(key+".csv")
            write_csv(path,rows)
            files[path.name]=digest(path)
    write_json(base/"diagnostics.json",dict(stage=plan["stage"],post_hoc=True,output_sha256=files,
               analysis_sha256=digest(base/"analysis.json"),source_sha256=digest(Path(__file__)),
               description="Quarter jobs by predicted initial single-card time within each window. "
                           "Policy increments compare adjacent variants. Positive is better. "
                           "Intervals are exploratory and use whole-window paired draws."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    diagnose(p.parse_args().base.resolve())
