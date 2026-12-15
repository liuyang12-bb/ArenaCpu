"""A bounded, two-job extension to Arena's event-triggered upgrade pass."""
from functools import wraps
from math import sqrt

PERIOD=300


def density(work, single, rate, delay):
    """Smoothed progress weighted by inverse square root of remaining single-card rounds."""
    if work<=0 or rate<=0 or single<=0 or not 0<=delay<PERIOD:
        raise ValueError("Invalid work, rate or delay")
    unit=PERIOD*single
    return min(work,(PERIOD-delay)*rate)/(work+0.5*unit)*sqrt(unit/(unit+work))


def allowed(kind, idle, width, used, limit=10):
    return (kind in ("grow","htc") and 0<=idle<width and width in (1,2,4,8)
            and 0<=used<=limit-2)


class Exchange:
    """One extra candidate at most per upgrade iteration. Both actions consume a step."""

    def __init__(self, policy):
        self.p=policy
        self.s=policy.s
        self.moves=[]

    def reset(self):
        self.steps=0
        self.busy=set()
        self.invalidate()

    def invalidate(self):
        self.candidate=None
        self.proposal=None
        self.ready=False

    def shortlist(self):
        p,s=self.p,self.s
        table=p.ri.get_crs_table()
        table.refresh()
        buyers=[]
        offers={}
        for j in s.running_job_queue:
            if j.uuid in self.busy:
                continue
            q=j.resource_quota
            g,n=q.gpu_type,q.gpu_num
            now=p.utility(j.uuid,g,n,q.locality)
            if now is None:
                continue
            buyers.append((j,g,n,now))
            if n<=1:
                continue
            half=n//2
            loc=q.locality[:len(q.locality)//2] if len(q.locality)>1 else [half]
            after=p.utility(j.uuid,g,half,loc)
            if after is not None and s._is_alloc_feasible(j,g,loc):
                loss=max(0.,now-after)
                if (g,half) not in offers or loss<offers[g,half][0]:
                    offers[g,half]=(loss,j)
        best=0.
        for j,g,n,now in buyers:
            for dest in s.supported_gpu_types if p.arm=="transfer" and not s.disable_htc else (g,):
                kind="grow" if dest==g else "htc"
                free=table.totals[dest]
                if (dest,n) not in offers or not allowed(kind,free,n,self.steps):
                    continue
                loss,donor=offers[dest,n]
                target=n*2 if kind=="grow" else n
                loc=s._get_best_locality(target,dest)
                after=p.utility(j.uuid,dest,target,loc)
                if after is None or (after-now-loss)/n<=best or not s._is_alloc_feasible(j,dest,loc):
                    continue
                best=(after-now-loss)/n
                self.candidate=(j,donor,kind,dest,n,free,table)
        self.ready=True

    def propose(self,global_budget,local_budget):
        import scheduler as arena
        p,s=self.p,self.s
        job,donor,kind,g,n,idle,base=self.candidate
        p.stats["pair_trials"]+=1
        changed=base.fork()
        gd,nd,loc,nodes=s._get_job_rt_stat(donor.uuid,changed)
        if (gd,nd)!=(g,2*n):
            raise ValueError("Donor drift")
        s._update_crs_table_after_job_shrink(changed,list(nodes),loc,donor.uuid,n)
        trial=arena.deepcopy_pickle(job)
        target=n*2 if kind=="grow" else n
        trial.resource_quota=arena.ResourceQuota(job.uuid,target,g,s._get_best_locality(target,g))
        ok,_,_,_,remain,slots=s._migration_search(trial,changed,global_budget,local_budget,
                                                  is_clear_target_job_placement=True)
        if not ok:
            return
        for item,expected in ((donor,n),(trial,target)):
            gpu,k,locality,where=s._get_job_rt_stat(item.uuid,slots,overwrite_job=item)
            if not where or (gpu,k)!=(g,expected) or not s._is_alloc_feasible(item,gpu,locality):
                return
        old=p.preview(base)
        new=p.preview(slots)
        if old is None or new is None or new-old<=1e-12:
            p.stats["pair_preview_rejected"]+=1
            return
        move=dict(round=p.e.round,kind=kind,donor=donor.alias,receiver=job.alias,gpu=g,
                  source_gpu=job.resource_quota.gpu_type,cards=n,idle=idle,gain=new-old,
                  budget_before=global_budget,budget_after=remain,local_budget=local_budget,
                  step=self.steps+2)
        self.proposal=(slots,move)
        return True,slots,(new-old)/n,remain

    def install(self):
        import scheduler as arena
        p,s=self.p,self.s
        if s.disable_scaling or arena.MAX_UPGRADE_STEP_NUM!=10:
            raise ValueError("Unexpected Arena scaling settings")
        upgrade,search,apply=s._running_jobs_upgrade_trial,s._job_upgrade_search,p.ri.apply_sched

        @wraps(upgrade)
        def begin(*args,**kwargs):
            self.reset()
            return upgrade(*args,**kwargs)

        @wraps(search)
        def compare(target_job,global_mgrt_num,local_mgrt_num):
            if self.steps>=arena.MAX_UPGRADE_STEP_NUM:
                return False,None,arena.INFEASIBLE_THR,global_mgrt_num
            regular=search(target_job,global_mgrt_num,local_mgrt_num)
            if self.steps+2<=arena.MAX_UPGRADE_STEP_NUM:
                if not self.ready:
                    self.shortlist()
                if self.candidate and self.candidate[0].uuid==target_job.uuid:
                    pair=self.propose(global_mgrt_num,local_mgrt_num)
                    if pair and (not regular[0] or pair[2]>regular[2]):
                        return pair
            return regular

        @wraps(apply)
        def commit(crs_table):
            if p.in_upgrade:
                self.steps+=1
                if self.proposal and crs_table is self.proposal[0]:
                    move=self.proposal[1]
                    self.steps+=1
                    self.busy.update(j.uuid for j in self.candidate[:2])
                    self.moves.append(move)
                    p.stats["pair_commits"]+=1
                    p.stats["pair_"+move["kind"]]+=1
                    p.stats["pair_cards"]+=move["cards"]
                if self.steps>arena.MAX_UPGRADE_STEP_NUM:
                    raise ValueError("Upgrade budget exceeded")
                self.invalidate()
            return apply(crs_table)

        s._running_jobs_upgrade_trial=begin
        s._job_upgrade_search=compare
        p.ri.apply_sched=commit
