"""Compare complete colocation plans in service units and counterfactual seconds."""
from collections import defaultdict
from math import fsum
from task4_0_score import progress

HORIZON=1200


def eta(work, baseline, speed, fee, horizon=HORIZON):
    """Hold this allocation until the horizon, then revert to the old steady rate."""
    if min(work,baseline,speed)<=0 or not 0<=fee<horizon:
        raise ValueError("Invalid reference service")
    left=work-speed*(horizon-fee)
    return fee+work/speed if left<=0 else horizon+left/baseline


def difference(old,new):
    if not old or new is None or old.keys()!=new.keys():
        return None
    scores=[]
    times={}
    for uid,(work,top,before,cost) in old.items():
        w,t,after,fee=new[uid]
        if (work,top)!=(w,t):
            raise ValueError("Inconsistent remaining work")
        scores.append(progress(w,t,after,fee)-progress(w,t,before,cost))
        times[uid]=eta(w,before,before,cost)-eta(w,before,after,fee)
    return fsum(scores),fsum(times.values()),times


def admission(speed,remaining,width,fee,median_seconds,best_single):
    """Favor compact starts for long jobs without rewarding service past completion."""
    value=min(remaining,speed*(300-fee))
    exponent=min(1.,remaining/(best_single*max(300.,median_seconds)))
    return value/width**exponent


def layout(bridge,table):
    """Reconstruct provisional co-location, solve the execution knapsack, predict slot charges."""
    groups=defaultdict(list)
    jobs={}
    table.refresh()
    e=bridge.e
    for uid,ns in table.positions.items():
        if uid not in bridge.values:
            continue
        rec=e.records[uid]
        loc=[table.counts[n][uid] for n in ns]
        gpu=bridge.ri.node_pool[ns[0]].gpu_type
        k=len(ns)
        evidence=bridge.rates[rec["model_key"]].get(f"{k}_{gpu}_{k}_n_{loc[0]}_d")
        if not evidence or min(loc)!=max(loc):
            return None
        alloc=[]
        for n,width in zip(ns,loc):
            groups[n].append((rec["job"],uid,width))
        jobs[uid]=(rec,evidence[0],ns,alloc)
    for n,members in groups.items():
        members.sort()
        capacity,name=e.capacity[n]
        used=sum(w for _,_,w in members)
        if used>capacity:
            raise ValueError("Overloaded candidate")
        if len(members)>1 and all(len(jobs[uid][2])==1 for _,uid,_ in members):
            specs=[]
            for _,uid,w in members:
                rec,gpu,_,_=jobs[uid]
                specs.append((w,rec["template"],rec["k_samples_per_s"]/rec["requested_gpus"],gpu))
            quotas=bridge.host.planner.solve(capacity,tuple(specs))
            bridge.stats["preview_node_plans"]+=1
        else:
            quotas=[e.host.node_share(capacity,used,w) for _,_,w in members]
        for (_,uid,w),(c,m) in zip(members,quotas,strict=True):
            jobs[uid][3].append((name,w,c,m))
    result={}
    for uid,(rec,rate,ns,alloc) in jobs.items():
        top,left,_,_=bridge.values[uid]
        speed=min(rate,bridge.predictor.limit(rec,alloc))
        # Prior owners are the owners at the start of the round, before any intermediate step.
        changed=any(bridge.prior_slots[n][gid]!=uid for n in ns for gid,slot in table.get(n).items()
                    if slot["used_job_id"]==uid)
        delay=e.tune(sum(x[1] for x in alloc)) if changed else 0
        result[uid]=(left,top,speed,delay)
    return result
