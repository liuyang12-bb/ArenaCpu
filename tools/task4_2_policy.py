"""Task 4.2. Compact admissions and original delta scores with bounded paired alternatives."""
from statistics import median
from unittest.mock import patch

from task4_0_policy import Completion
from task4_2_exchange import Matching, kinds
from task4_2_score import admission


class Adaptive(Completion):
    def __init__(self,engine,arm,nodes,rates,out):
        kinds(arm)
        super().__init__(engine,"compact",nodes,rates,out)
        self.arm=arm
        self.exchange=Matching(self)

    def start(self):
        super().start()
        self.pressure=(len(self.values)*2>=self.planner.total)
        if self.values:
            self.median_s=median(w/min(top,host) for top,w,_,host in self.values.values())

    def opening(self,table,job):
        """Rank starts with current idle slots or the native downgrade path if full."""
        top,work,_,host=self.values[job.uuid]
        options,_=self.planner.choices(self.e.records[job.uuid])
        req=job.resource_quota
        table.refresh()
        preferred=self.targets.get(job.uuid)
        choices=[]
        for offer in options:
            gpu,n=offer.gpu,offer.cards
            if n>req.gpu_num:
                continue
            free=table.totals[gpu]
            if free<n and n>1:
                continue
            loc=self.s._get_best_locality(n,gpu)
            if not self.s._is_alloc_feasible(job,gpu,loc):
                continue
            useful=admission(offer.speed,work,n,self.e.tune(n),self.median_s,min(top,host))
            # First absorb idle capacity. Break ties by compactness and LP target.
            choices.append(((free>=n,useful,-n,preferred==(gpu,n),free),gpu,n,loc))
        if choices:
            return max(choices,key=lambda x:x[0])[1:]
        return None

    def first(self,original,table,job,global_budget,local_budget):
        if self.arm=="burst" and self.pressure and job in self.s.submit_init_job_queue:
            import scheduler as arena
            spec=self.opening(table,job)
            if spec:
                gpu,n,loc=spec
                prior=job.resource_quota
                self.stats["burst_proposals"]+=1
                self.stats["burst_smaller"]+=int(prior.gpu_num>n)
                self.fitting=job.uuid
                self.pending_trial=False
                try:
                    job.resource_quota=arena.ResourceQuota(job.uuid,n,gpu,loc)
                    choice=original(table,job,global_budget,local_budget)
                    self.stats["burst_accepted"]+=int(choice[0])
                    return choice
                finally:
                    self.fitting=None
                    job.resource_quota=prior
        with patch.object(self,"arm","compact"):
            return super().first(original,table,job,global_budget,local_budget)

    def install(self):
        super().install()
        self.exchange.install()

    def close(self):
        return dict(super().close(),moves=self.exchange.moves)
