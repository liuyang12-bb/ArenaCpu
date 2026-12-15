"""4.0. Reorder feasible native actions using remaining work, effective rates and co-location."""
from functools import wraps
from task2_9_simulate import HostModel
from task3_9_policy import Bridge
from task4_0_score import progress, gains, preview


class Completion(Bridge):
    def __init__(self,engine,arm,nodes,rates,out):
        if arm not in ("short","marginal","joint","compact"):
            raise ValueError("Unknown policy")
        super().__init__(engine,"native",nodes,rates,out)
        self.arm=arm
        self.forecast=arm in ("joint","compact")
        self.predictor=HostModel(engine.host.catalog,"share",engine.host.cpu,engine.host.ram,"cards")
        self.fitting=None
        self.pending_trial=False

    def start(self):
        super().start()
        self.score_cache={}
        if self.forecast:
            self.prior_slots={n:{g:slot["used_job_id"] for g,slot in row.items()}
                              for n,row in self.ri.get_crs_table().items()}

    def priority(self,job):
        top,work,_,host=self.values[job.uuid]
        return work/min(top,host)

    def utility(self,uid,gpu,width,loc):
        key=uid,gpu,width,len(loc),loc[0]
        if key in self.score_cache:
            return self.score_cache[key]
        rec=self.e.records[uid]
        device=f"{len(loc)}_{gpu}_{len(loc)}_n_{loc[0]}_d"
        ev=self.rates[rec["model_key"]].get(device)
        if not ev:
            return None
        top,work,_,host=self.values[uid]
        old=self.alloc.get(rec["job"])
        fee=0 if old and old[:2]==(gpu,width) else self.e.tune(width)
        result=progress(work,top,min(ev[0],host*width),fee)
        self.score_cache[key]=result
        return result

    def fit_rank(self,plan):
        if self.arm=="short":
            return super().fit_rank(plan)
        table=plan.crs_table
        table.refresh()
        # Blocker recovery will discard every partially overwritten opportunistic job.
        conflicts=set()
        if self.pending_trial:
            for j in self.s.running_job_queue:
                if j.is_opportunism:
                    uid=j.uuid
                    before=sum(map(len,j.resource_alloc.node_to_gpu_table.values()))
                    if sum(table.counts[n][uid] for n in table.locations(uid))!=before:
                        conflicts.add(uid)
        if self.forecast:
            self.stats["preview_candidates"]+=1
            total=preview(self,table,conflicts)
        else:
            total=0.
            for uid,nodes in table.positions.items():
                if uid in conflicts or uid not in self.values:
                    continue
                widths=[table.counts[n][uid] for n in nodes]
                gpu=self.ri.node_pool[nodes[0]].gpu_type
                v=self.utility(uid,gpu,sum(widths),widths)
                if v is None:
                    total=None
                    break
                total+=v
        if total is None:
            self.stats["unsupported_candidates"]+=1
            return (-1.,plan.gain)
        return (total,plan.gain)

    def first(self,original,table,job,global_budget,local_budget):
        self.fitting=job.uuid
        self.pending_trial=job not in self.s.submit_init_job_queue
        try:
            if self.arm=="compact" and not self.pending_trial and job.uuid in self.targets:
                import scheduler as arena
                g,n=self.targets[job.uuid]
                # Set one initial proposal. Keep the original ingress record, queue and search budget.
                size=min(n,job.resource_quota.gpu_num)
                locality=self.s._get_best_locality(size,g)
                if ((g,size)!=(job.resource_quota.gpu_type,job.resource_quota.gpu_num)
                        and self.s._is_sufficient(table,g,size) and self.s._is_alloc_feasible(job,g,locality)):
                    previous=job.resource_quota
                    self.stats["first_proposals"]+=1
                    try:
                        # Native downgrade queries can resolve the job again by UUID.
                        job.resource_quota=arena.ResourceQuota(job.uuid,size,g,locality)
                        outcome=original(table,job,global_budget,local_budget)
                    finally:
                        job.resource_quota=previous
                    self.stats["first_accepted"]+=int(outcome[0])
                    return outcome
            return original(table,job,global_budget,local_budget)
        finally:
            self.fitting=None
            self.pending_trial=False

    def install(self):
        s=self.s
        original=s._get_delta_thr
        super().install()
        initial_order=s._sort_jobs

        def short_first(jobs):
            order=initial_order(jobs)
            ranked=sorted(order,key=self.priority)
            self.stats["arrival_batches"]+=1
            self.stats["reordered_batches"]+=int([j.uuid for j in order]!=[j.uuid for j in ranked])
            return ranked

        @wraps(original)
        def delta(target_job,new_gpu_type,new_gpu_num,new_locality,prev_gpu_type=None,
                  prev_gpu_num=None,prev_locality=None,query_with_opt=False):
            raw=original(target_job,new_gpu_type,new_gpu_num,new_locality,
                         prev_gpu_type,prev_gpu_num,prev_locality,query_with_opt)
            # Leave infeasibility sentinels and the simulator's actual performance queries intact.
            if query_with_opt or abs(raw)>=1e9:
                return raw
            improve=self.in_upgrade and prev_gpu_type
            if improve and raw<=0:
                return raw
            if not improve and (self.fitting is None or self.arm=="short"):
                return raw
            uid=target_job.uuid
            new=self.utility(uid,new_gpu_type,new_gpu_num,new_locality)
            old=self.utility(uid,prev_gpu_type,prev_gpu_num,prev_locality) if prev_gpu_type else 0.
            if new is None or old is None:
                self.stats["unrated_trials"]+=1
                return 0. if improve else raw
            if improve:
                self.stats["positive_gpu_trials"]+=1
                gain=gains(old,new,prev_gpu_num,self.arm!="short")
                self.stats["nonproductive_trials"]+=int(gain==0)
                return gain
            # Use consistent service units in the native shrink, type change and migration comparisons.
            self.stats["fit_service_calls"]+=1
            return new-old

        s._sort_jobs=short_first
        s._get_delta_thr=delta
