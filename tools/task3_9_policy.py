"""Translate Staged preferences into the pinned Crius scheduler. Never commit a Planner table."""
from collections import Counter
from functools import wraps
import gzip
import json
from math import log1p, sqrt

from task3_2_allocate import ActiveHosts
from task3_8_plan import Planner


def increment(benefit, preferred):
    """A positive projected improvement toward the LP target outranks other positive moves."""
    return float(preferred) + benefit/(1.+benefit) if benefit>1e-12 else 0.


def desired_step(old, new, desired):
    if not desired:
        return False
    g,n = desired
    return new==(g,n) or (new[0]==g and new[1]<=n and
                           (old[0]!=g or new[1]>old[1]))


class Bridge:
    def __init__(self, engine, arm, nodes, rates, out):
        if arm not in ("native","target"):
            raise ValueError("Invalid bridge arm")
        self.e,self.s,self.arm = engine,engine.scheduler,arm
        self.ri = self.s.resource_interface
        self.nodes,self.rates = nodes,rates
        self.host = ActiveHosts(engine,True)
        self.planner = Planner(nodes,rates,engine.host.catalog,engine.host.cpu,"shared")
        self.alloc = {}
        self.targets,self.values,self.stats = {},{},Counter()
        self.in_upgrade = False
        self.out = out
        self.log = gzip.open(out/"targets.jsonl.gz","xt",encoding="utf8",compresslevel=2)
        if self.s.verbose or self.s.is_runtime or not self.s._sched_with_opt or self.s.enable_ddl:
            raise ValueError("Unexpected simulation flags")

    def start(self):
        """Derive the very same first-stage aspirations from this run's current state."""
        e,s = self.e,self.s
        jobs = [*s.running_job_queue,*s.pending_job_queue,*s.submit_init_job_queue]
        available = {j.uuid for j in jobs}
        if len(available)!=len(jobs):
            raise ValueError("Duplicate active job")
        active = {r["job"]:r for uid,r in e.records.items() if uid in available}
        plan = self.planner.plan(active,self.alloc,e.round)
        self.targets = {j.uuid:tuple(plan[j.alias][:2]) for j in jobs if j.alias in plan}
        self.stats["events"] += 1
        self.stats["targets"] += len(plan)
        self.values = {}
        for j in jobs:
            r = active[j.alias]
            _,top = self.planner.choices(r)
            remaining = r["remaining_iterations"]*r["batch"]
            age=e.round-r["arrive_round"]
            weight=sqrt(25/max(1.,remaining/(300*top)))*(1+min(age,100)/100)
            f=e.host.fraction(r["template"],e.host.cpu,e.host.ram)
            self.values[j.uuid]=(top,remaining,weight,r["k_samples_per_s"]*f/r["requested_gpus"])
        if available != set(self.values):
            raise ValueError("Unrecognized job")

    def value(self, uid, gpu, n, locality):
        rec = self.e.records[uid]
        key=f"{len(locality)}_{gpu}_{len(locality)}_n_{locality[0]}_d"
        result=self.rates[rec["model_key"]].get(key)
        if result is None:
            return None
        top,remaining,weight,k = self.values[uid]
        old=self.alloc.get(rec["job"])
        charged=not old or old[:2]!=(gpu,n)
        seconds=300-(self.e.tune(n) if charged else 0)
        return weight*log1p(min(remaining,seconds*min(result[0],k*n))/(300*top))

    def fit_rank(self, plan):
        """Compare only candidates the original fit already generated."""
        table=plan.crs_table
        table.refresh()
        exact,total=0,0.
        for uid in table.positions:
            if uid not in self.values:
                continue
            ns=table.locations(uid)
            gpu=self.ri.node_pool[ns[0]].gpu_type
            locality=[table.counts[n][uid] for n in ns]
            count=sum(locality)
            score=self.value(uid,gpu,count,locality)
            if score is None:
                return (-1,0.,plan.gain)
            exact += self.targets.get(uid)==(gpu,count)
            total += score
        return exact,total,plan.gain

    def first(self, original, table, job, global_budget, local_budget):
        """Secondary variant only. Never retarget pending, restarting or running jobs here."""
        desired=self.targets.get(job.uuid)
        if (self.arm=="target" and job in self.s.submit_init_job_queue and desired
                and desired!=(job.resource_quota.gpu_type,job.resource_quota.gpu_num)):
            import scheduler as arena
            gpu,n=desired
            self.stats["alternate_attempts"]+=1
            if self.s._is_sufficient(table,gpu,n):
                trial=arena.deepcopy_pickle(job)
                trial.resource_quota=arena.ResourceQuota(job.uuid,n,gpu,self.s._get_best_locality(n,gpu))
                ok,_,_,_,remain,slots=self.s._migration_search(trial,table.fork(),global_budget,local_budget,
                                                              is_clear_target_job_placement=True)
                if ok:
                    g,w,locality,_=self.s._get_job_rt_stat(job.uuid,slots,overwrite_job=trial)
                    if (g,w)==desired and self.s._is_alloc_feasible(trial,g,locality):
                        self.stats["alternate_placements"]+=1
                        return True,slots,remain
        return original(table,job,global_budget,local_budget)

    def install(self):
        s,e=self.s,self.e
        update,upgrade,delta=s._update_and_check_end,s._running_jobs_upgrade_trial,s._get_delta_thr
        show,fit=s._print_modification,s._fit_one_job
        snapshot=e.snapshot

        def trigger():
            update()
            self.targets={}
            if s.ended_job_queue or s.submit_init_job_queue:
                self.start()

        @wraps(upgrade)
        def upgrades(*args,**kwargs):
            self.in_upgrade=True
            try:
                return upgrade(*args,**kwargs)
            finally:
                self.in_upgrade=False

        @wraps(delta)
        def preference(target_job,new_gpu_type,new_gpu_num,new_locality,prev_gpu_type=None,
                       prev_gpu_num=None,prev_locality=None,query_with_opt=False):
            value=delta(target_job,new_gpu_type,new_gpu_num,new_locality,
                        prev_gpu_type,prev_gpu_num,prev_locality,query_with_opt)
            if not self.in_upgrade or not prev_gpu_type or value<=0 or query_with_opt:
                return value
            uid=target_job.uuid
            now=self.value(uid,prev_gpu_type,prev_gpu_num,prev_locality)
            after=self.value(uid,new_gpu_type,new_gpu_num,new_locality)
            self.stats["positive_gpu_trials"]+=1
            if now is None or after is None:
                self.stats["unrated_trials"]+=1
                return 0.
            closer=desired_step((prev_gpu_type,prev_gpu_num),(new_gpu_type,new_gpu_num),
                                self.targets.get(uid))
            gain=increment(after-now,closer)
            self.stats["nonproductive_trials"]+=gain==0
            self.stats["toward_target_trials"]+=closer and gain>0
            return gain

        def select(idx,fsb_plans,crs_table):
            if len(fsb_plans)>1:
                best=max(range(len(fsb_plans)),key=lambda i:self.fit_rank(fsb_plans[i]))
                self.stats["fit_multiple"]+=1
                if idx!=best:
                    # The scheduler subsequently consumes both table and remaining budget at idx.
                    fsb_plans[idx],fsb_plans[best]=fsb_plans[best],fsb_plans[idx]
                    self.stats["fit_changed"]+=1
            return show(idx,fsb_plans,crs_table)

        def place(crs_table,job,global_mgrt_num,local_mgrt_num):
            return self.first(fit,crs_table,job,global_mgrt_num,local_mgrt_num)

        def execute(native):
            self.host.allocate()
            self.alloc={}
            for j in s.running_job_queue:
                mapping=j.resource_alloc.node_to_gpu_table
                names=tuple(sorted(e.capacity[n][1] for n in mapping))
                self.alloc[j.alias]=(j.resource_quota.gpu_type,sum(map(len,mapping.values())),names,0.,0.)
            if self.targets:
                targets={e.records[k]["job"]:v for k,v in self.targets.items()}
                exact=sum(self.alloc.get(k,())[:2]==v for k,v in targets.items())
                self.stats["hits"]+=exact
                print(json.dumps(dict(round=e.round,targets=targets,hits=exact),separators=(",",":")),file=self.log)
                self.targets={}
            return snapshot(native)

        s._update_and_check_end=trigger
        s._running_jobs_upgrade_trial=upgrades
        s._get_delta_thr=preference
        s._print_modification=select
        s._fit_one_job=place
        e.snapshot=execute

    def close(self):
        self.log.close()
        return dict(arm=self.arm,events=dict(self.stats),lp=dict(self.planner.stats),
                    host=dict(self.host.counts),host_allocation_wall_s=self.host.wall)
