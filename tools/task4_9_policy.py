"""Task 4.9. Use one service evaluator for the LP, provisional slots and committed slots."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import fsum, isclose
import json

from task3_2_allocate import Planner
from task3_8_plan import device
from task4_0_score import progress
from task4_6_model import RelativeAdaptive
from task4_9_model import Model, key


class Contracts(Planner):
    """The existing protected log-utility DP with an AP envelope at each CPU grid point."""
    def __init__(self, service):
        self.service = service
        h = service.e.host
        super().__init__(h.catalog,h.cpu,h.ram,False)

    def rate(self, spec, cpu, ram):
        w,t,mk,dk,lock = spec
        return self.service.model.choose(mk,t,dk,((w,cpu,ram),),self.service.optimize,lock).speed


class Service:
    def __init__(self, e, rates, panel, arm):
        self.e = e
        self.model = Model(panel,rates,e.host)
        self.arm = arm
        self.optimize = arm in ("AP","Joint")
        self.aware = arm in ("Fixed","Joint")
        self.previous = {}
        self.solver = Contracts(self)
        self.stats = Counter()
        self.legacy = None

    def lock(self, uid, dk, reset):
        prior = self.previous.get(uid)
        return prior[1] if not reset and prior and prior[0] == dk else None

    @lru_cache(maxsize=4096)
    def nominal(self, mk,t,g,h,w,lock=None):
        host = self.e.host
        return self.model.choose(mk,t,key(g,h,w),((w,w*host.cpu,w*host.ram),)*h,
                                 self.optimize,lock).speed

    def assign(self, shapes, commit):
        """uid -> (GPU, [(node_id, local width)], Arena would charge)."""
        e = self.e
        groups = defaultdict(list)
        specs, allocs = {}, defaultdict(list)
        for uid,(gpu,where,reset) in shapes.items():
            w = where[0][1]
            dk = key(gpu,len(where),w)
            r = e.records[uid]
            if dk not in self.model.rates[r["model_key"]] or any(v!=w for _,v in where):
                return None
            specs[uid] = (w,r["template"],r["model_key"],dk,self.lock(uid,dk,reset))
            for node,_ in where:
                groups[node].append((r["job"],uid,w))
        for n,people in groups.items():
            cap,alias = e.capacity[n]
            used = sum(w for _,_,w in people)
            if used>cap:
                raise ValueError("Node capacity")
            people.sort()
            if self.aware and len(people)>1 and all(len(shapes[uid][1])==1 for _,uid,_ in people):
                quotas = self.solver.solve(cap,tuple(specs[uid] for _,uid,_ in people))
                self.stats["commit_knapsacks" if commit else "forecast_knapsacks"] += 1
            else:
                quotas = [e.host.node_share(cap,used,w) for _,_,w in people]
            cpu = ram = 0.
            for (name,uid,w),(c,m) in zip(people,quotas,strict=True):
                if self.legacy and name in self.legacy.contracts:
                    node,width,c,m = self.legacy.contracts[name]
                    if (node,width)!=(alias,w) or len(shapes[uid][1])!=1:
                        raise ValueError("Stale CPU contract")
                if commit and abs(c-e.host.node_share(cap,used,w)[0])>1e-8:
                    self.stats["active_node_contracts"] += 1
                cpu += c
                ram += m
                allocs[uid].append((alias,w,c,m))
            if cpu>cap*e.host.cpu+1e-8 or ram>cap*e.host.ram+1e-8:
                raise ValueError("Overspent CPU or RAM")
        results = {}
        for uid,(_,t,mk,dk,lock) in specs.items():
            alloc = sorted(allocs[uid])
            choice = self.model.choose(mk,t,dk,tuple(a[1:] for a in alloc),self.optimize,lock)
            results[uid] = (choice,alloc,dk)
        return results

    def snapshot(self, native):
        if native:
            raise ValueError("Host executor required")
        e = self.e
        s = e.scheduler
        jobs = s.running_job_queue
        shapes = {j.uuid:(j.resource_quota.gpu_type,
                          [(nid,len(slots)) for nid,slots in j.resource_alloc.node_to_gpu_table.items()],
                          j.uuid in e.reschedules) for j in jobs}
        decisions = self.assign(shapes,True)
        if decisions is None:
            raise ValueError("Unrated placement")
        entries,previous = [],{}
        for job in jobs:
            uid = job.uuid
            rec = e.records[uid]
            v,nodes,dk = decisions[uid]
            gpu,where,charged = shapes[uid]
            cards = sum(w for _,w in where)
            loc = tuple(job.resource_quota.locality)
            if sorted(loc)!=sorted(w for _,w in where):
                raise ValueError("Different GPU quota and placement")
            sec = e.gpu_time(job.model_name,job.batch_size,gpu,loc)
            if not isclose(job.batch_size/sec,v.scalar,rel_tol=1e-10):
                raise ValueError("Native scalar drift")
            if rec.get("start_time_s") is None:
                rec["start_time_s"] = s.global_timer-e.interval
            if charged:
                rec["changes"]+=1
                rec["debt_s"]=e.tune(cards)
            rec["rate_iterations_per_s"] = v.speed/job.batch_size
            kind = "exact" if (rec["model_key"],dk) in e.exact else "native_fallback"
            e.support[kind]+=cards
            e.choices[gpu]+=cards
            e.gpu_rounds[rec["template"]]+=cards
            if v.speed < v.gpu-1e-9:
                e.slow_rounds[rec["template"]]+=cards
                e.lost_gpu_rounds[rec["template"]]+=cards*(1-v.speed/v.gpu)
            entries.append(dict(job=job.alias,gpu=gpu,nodes=nodes,gpu_samples_per_s=v.gpu,
                                effective_samples_per_s=v.speed,evidence=kind,changed=charged,
                                remaining_iterations=rec["remaining_iterations"],ap=v.ap,best_ap=v.best,
                                scalar=v.scalar,host_cap=v.limit,fraction=v.fraction,pipe=v.pipe,
                                gpu_first_effective=v.baseline))
            previous[uid] = (dk,v.ap)
        self.previous = previous
        row = dict(round=e.round,interval_start_s=s.global_timer-e.interval,
                   pending=[j.alias for j in s.pending_job_queue],running=entries)
        e.events.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        e.round+=1


def snapshot(e,native):
    e.ap_service.snapshot(native)


class Joint(RelativeAdaptive):
    def __init__(self, engine, nodes,rates,out):
        super().__init__(engine,"balance",nodes,rates,out)
        self.ap = engine.ap_service
        # The committed slot pass solves and applies quotas exactly once.
        self.host.allocate = lambda: None
        prior = self.planner.choices
        cache = {}
        def offers(job):
            mk,t = label = job["model_key"],job["template"]
            if label not in cache:
                options,top = prior(job)
                current = []
                for o in options:
                    w = min(o.cards,self.planner.capacity[o.gpu])
                    speed = self.ap.nominal(mk,t,o.gpu,o.cards//w,w)
                    self.stats["rerated_offers"] += int(abs(o.speed-speed)>1e-9)
                    current.append(o._replace(speed=speed))
                cache[label] = current,top
            return cache[label]
        self.planner.choices = offers

    def utility(self,uid,gpu,width,loc):
        k = uid,gpu,width,len(loc),loc[0]
        if k in self.score_cache:
            return self.score_cache[k]
        r = self.e.records[uid]
        dk = key(gpu,len(loc),loc[0])
        if dk not in self.rates[r["model_key"]]:
            return None
        speed = self.ap.nominal(r["model_key"],r["template"],gpu,len(loc),loc[0],
                                self.ap.lock(uid,dk,False))
        top,work,_,_ = self.values[uid]
        prior = self.alloc.get(r["job"])
        fee = 0 if prior and prior[:2]==(gpu,width) else self.e.tune(width)
        self.score_cache[k] = progress(work,top,speed,fee)
        return self.score_cache[k]


def layout(p,table,removed=()):
    table.refresh()
    locations = {}
    for uid,ns in table.positions.items():
        if uid in removed or uid not in p.values:
            continue
        gpu = p.ri.node_pool[ns[0]].gpu_type
        changed = any(p.prior_slots[n][gid]!=uid for n in ns for gid,slot in table.get(n).items()
                      if slot["used_job_id"]==uid)
        locations[uid] = (gpu,[(n,table.counts[n][uid]) for n in ns],changed)
    plan = p.ap.assign(locations,False)
    if plan is None:
        return None
    result = {}
    for uid,(v,alloc,_) in plan.items():
        top,left,_,_ = p.values[uid]
        fee = p.e.tune(sum(a[1] for a in alloc)) if locations[uid][2] else 0
        result[uid] = (left,top,v.speed,fee)
    return result


def preview(p,table,removed):
    values = layout(p,table,removed)
    return None if values is None else fsum(progress(*x) for x in values.values())
