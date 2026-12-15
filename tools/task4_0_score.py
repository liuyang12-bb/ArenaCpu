"""Local candidate utility. All input work is outstanding work at this scheduling event."""
from collections import defaultdict
from math import fsum

PERIOD=300


def progress(remaining, single, rate, delay):
    """Next-round service as a fraction of outstanding work with one single-GPU round of smoothing."""
    if remaining<=0 or rate<=0 or single<=0 or not 0<=delay<PERIOD:
        raise ValueError("Invalid work, rate or delay")
    return min(remaining, (PERIOD-delay)*rate)/(remaining+PERIOD*single)


def gains(old, new, width, per_card):
    if width<1:
        raise ValueError("Empty resource unit")
    return max(0.,new-old)/(width if per_card else 1)


def preview(bridge,table,removed):
    """Reconstruct provisional co-location, solve the execution knapsack, predict slot charges."""
    groups=defaultdict(list)
    jobs={}
    table.refresh()
    e=bridge.e
    for uid,ns in table.positions.items():
        if uid in removed or uid not in bridge.values:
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
    utilities=[]
    for uid,(rec,rate,ns,alloc) in jobs.items():
        top,left,_,_=bridge.values[uid]
        speed=min(rate,bridge.predictor.limit(rec,alloc))
        # Prior owners are the owners at the start of the round, before any intermediate step.
        changed=any(bridge.prior_slots[n][gid]!=uid for n in ns for gid,slot in table.get(n).items()
                    if slot["used_job_id"]==uid)
        delay=e.tune(sum(x[1] for x in alloc)) if changed else 0
        utilities.append(progress(left,top,speed,delay))
    return fsum(utilities)
