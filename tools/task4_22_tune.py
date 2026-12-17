"""Synergy-TUNE host adapter for frozen Arena placements, not upstream Synergy.

The installed per-card split is the floor in throughput. Memory means input
cache. Demands use the common service oracle at the GPU-first plan only.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from task4_9_model import key

EPS = 1e-8


@lru_cache(maxsize=4096)
def profile(model, mk, tag, gpu, h, w, size):
    """Return an ideal physically representable (CPU,cache) per host, and rates.

    Include the whole host as an endpoint for the continuous input-rate cap.
    Each such point still uses the frozen floor lookup in the host surface.
    """
    dk = key(gpu,h,w)
    fair = (6*w,62.5*w)
    def value(c,m):
        return model.choose(mk,tag,dk,((w,c,m),)*h,False).speed
    ref = value(*fair)
    cs = sorted({x*w for x in model.host.catalog["cpu_per_gpu"] if x*w<=6*size} | {6*size})
    ms = sorted({x*w for x in model.host.catalog["ram_gb_per_gpu"] if x*w<=62.5*size})
    # The cache response is constant above its last profiled column.
    speed,c,m = max(((value(c,m),c,m) for c in cs for m in ms),
                    key=lambda v:(v[0],-v[1],-v[2]))
    if speed < ref-EPS:
        raise ValueError("Missing proportional point")
    return (c,m),fair,speed,ref


def tune_assign(self,shapes,commit):
    """Repack fungible resources after GPU placement, respecting all nodes of a gang."""
    if not commit or self.optimize:
        raise ValueError("TUNE never chooses AP or scores speculative layouts")
    engine = self.e
    remaining = {}
    people = defaultdict(list)
    specs = {}
    grants = {}
    stats = self.stats
    for uid,(gpu,where,reset) in shapes.items():
        w,h = where[0][1],len(where)
        job = engine.records[uid]
        tag,mk = job["template"],job["model_key"]
        hosts = tuple(sorted((n for n,_ in where),key=lambda n:engine.capacity[n][1]))
        size = engine.capacity[hosts[0]][0]
        if len(set(hosts))!=h or any(u!=w or engine.capacity[n][0]!=size for n,u in where):
            raise ValueError("Irregular placement")
        dk = key(gpu,h,w)
        demand,fair,speed,ref = profile(self.model,mk,tag,gpu,h,w,size)
        for n in hosts:
            remaining.setdefault(n,[size*6,size*62.5])
            people[n].append(uid)
        specs[uid] = (job["job"],mk,tag,dk,hosts,w,demand,fair,ref)

    def priority(u):
        name,_,_,_,hosts,w,(c,m),_,_ = specs[u]
        if hasattr(self,"tune_order"):
            return self.tune_order[name],name
        return -w*len(hosts),-c*len(hosts),-m*len(hosts),name

    def can_fit(hosts,pair):
        return all(remaining[n][0]>=pair[0]-EPS and remaining[n][1]>=pair[1]-EPS for n in hosts)

    def replace(uid,pair):
        prior = grants.get(uid,(0,0))
        for n in specs[uid][4]:
            remaining[n][0] += prior[0]-pair[0]
            remaining[n][1] += prior[1]-pair[1]
        grants[uid] = pair

    def peer_priority(u):
        name,_,_,_,hosts,w,_,_,_ = specs[u]
        c,m = grants[u]
        return len(hosts),-c/w,-m/w,name

    for uid in sorted(specs,key=priority):
        _,_,_,_,hosts,w,demand,fair,_ = specs[uid]
        pair = demand
        if not can_fit(hosts,pair) and any(x>y for x,y in zip(pair,fair)):
            pair = fair
            stats["tune_self_fallback"] += 1
        if not can_fit(hosts,pair):
            for n in hosts:
                if can_fit((n,),pair):
                    continue
                for peer in sorted((u for u in people[n] if u in grants),key=peer_priority):
                    pf = specs[peer][7]
                    if not any(a>b and remaining[n][i]<pair[i]-EPS
                               for i,(a,b) in enumerate(zip(grants[peer],pf))):
                        continue
                    replace(peer,pf)
                    stats["tune_peer_fallback"] += 1
                    if can_fit((n,),pair):
                        break
        if not can_fit(hosts,pair):
            raise ValueError("Cannot fit proportional allocation")
        replace(uid,pair)
    result = {}
    used = {n:sum(specs[u][5] for u in us) for n,us in people.items()}
    for uid,(name,mk,tag,dk,hosts,w,demand,fair,ref) in specs.items():
        c,m = grants[uid]
        alloc = [(engine.capacity[n][1],w,c,m) for n in hosts]
        choice = self.model.choose(mk,tag,dk,((w,c,m),)*len(hosts),False)
        if choice.speed < ref-EPS or choice.ap!=choice.best:
            raise ValueError("Proportional service or plan violation")
        for n in hosts:
            equal = engine.host.node_share(engine.capacity[n][0],used[n],w)
            stats["active_node_contracts"] += int(abs(c-equal[0])>EPS)
            stats["tune_cache_changes"] += int(abs(m-equal[1])>EPS)
        stats["tune_ideal"] += int((c,m)==demand)
        stats["tune_gain"] += int(choice.speed>ref+EPS)
        stats["tune_below"] += int(c<fair[0])
        stats["tune_above"] += int(c>fair[0])
        stats["tune_mem_above"] += int(m>fair[1])
        stats["tune_job_rounds"] += 1
        result[uid] = choice,alloc,dk
    if any(min(v)<-EPS for v in remaining.values()):
        raise ValueError("Overspent node resources")
    return result
