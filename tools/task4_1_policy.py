"""Task 4.1 adapters. Each worker runs one policy in one isolated process."""
from unittest.mock import patch

import task4_0_score as score
from task4_0_policy import Completion
from task4_1_exchange import density, Exchange


class Optimizer(Completion):
    def __init__(self,engine,arm,nodes,rates,out):
        if arm not in ("density","reclaim","transfer"):
            raise ValueError("Unknown 4.1 arm")
        super().__init__(engine,"compact",nodes,rates,out)
        self.arm=arm
        self.exchange=Exchange(self)

    def first(self,*args,**kwargs):
        # Retain the exact single-proposal admission rule from Compact.
        with patch.object(self,"arm","compact"):
            return super().first(*args,**kwargs)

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
        # A subset of prior slots can be retained on a shrink. Exact owners are
        # checked again in co-placement previews and by the execution engine.
        fee=0 if old and old[0]==gpu and width<=old[1] else self.e.tune(width)
        value=density(work,top,min(ev[0],host*width),fee)
        self.score_cache[key]=value
        return value

    def fit_rank(self,plan):
        with patch.object(score,"progress",density):
            return super().fit_rank(plan)

    def preview(self,table):
        with patch.object(score,"progress",density):
            return score.preview(self,table,set())

    def install(self):
        super().install()
        if self.arm!="density":
            self.exchange.install()

    def close(self):
        return dict(super().close(),moves=self.exchange.moves)
