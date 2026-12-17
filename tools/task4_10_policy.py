"""Loader CPU-time shares under placement, co-location, and a fixed per-node CPU budget."""
from functools import lru_cache
from math import isfinite

from task4_9_model import Choice, Model as Prior, WRN
from task4_9_policy import Service as PriorService

# Effective loader CPU seconds per wall second per installed GPU at full occupancy.
# These are experimental budgets, not quantities measured on a GPU server.
POOLS = {"half":.5, "quarter":.25, "one":1.}
ARMS = ("S0","S4","Shared","Fixed","Joint")


def workers(pipe, cores, readers, ratio):
    """Return CPU-equivalent concurrency and the number of usable worker lanes."""
    if not pipe or not readers:
        return 0.,0
    lanes = min(2 if pipe in ("standard","augmix") else 1,readers)
    b = min(lanes,cores*ratio)
    return b,1+int(b>1+1e-10)


class Model(Prior):
    def __init__(self,pool,rates,host):
        super().__init__("mixed",rates,host)
        if host.cpu!=6:
            raise ValueError("Unsupported per-card host budget")
        self.ratio = POOLS[pool]/host.cpu
        self.pool = pool

    def pipe(self,mk,t):
        # All WRN jobs use the same expensive transformation. Sensitivity labels
        # select the pre-existing response templates, not the number of JPEG reads.
        return "augmix" if mk==WRN else super().pipe(mk,t)

    @lru_cache(maxsize=131072)
    def choose(self,mk,template,dk,budgets,optimize,lock=None):
        scalar = self.rates[mk][dk][0]
        fraction = min(self.host.fraction(template,c/w,m/w) for w,c,m in budgets)
        pipe = self.pipe(mk,template)
        plans = self.table.get((mk,dk))
        if not plans:
            # Opaque layouts still incur input work. Use one balanced pass as an
            # optimistic proxy, never create an AP candidate or a GPU estimate.
            if lock is not None:
                raise ValueError("Locked AP absent")
            n = sum(w for w,_,_ in budgets)
            plans = [(scalar,None,tuple(w/n for w,_,_ in budgets))]
        top,best,_ = plans[0]
        selected = None
        for est,p,rho in plans:
            if selected and (not optimize or pipe is None) and lock is None:
                break
            gpu = scalar if est==top else scalar*(est/top)
            h = None
            if pipe is not None:
                one,two = self.clock[pipe]
                h = float("inf")
                for share,(w,c,_) in zip(rho,budgets,strict=True):
                    if not share:
                        continue
                    readers = w if p is None else round(share*p[1])
                    b,_ = workers(pipe,c,readers,self.ratio)
                    supply = b*one if b<=1 else one+(two-one)*(b-1)
                    h = min(h,supply/share)
                if not isfinite(h) or h<=0:
                    raise ValueError("No valid loader service")
            v = gpu*fraction if h is None else min(gpu*fraction,h)
            if p==best:
                base = v
            if lock is not None and p!=lock:
                continue
            if selected is None or v>selected.speed+1e-10:
                selected = Choice(v,gpu,p,best,h,fraction,scalar,base,pipe)
        if selected is None:
            raise ValueError((mk,dk,lock))
        return selected


class Shared:
    """Identical AP/GPU search with exact per-occupied-card CPU and RAM sharing."""
    def __init__(self,host):
        self.host = host

    def solve(self,cap,specs):
        used = sum(s[0] for s in specs)
        return tuple(self.host.node_share(cap,used,s[0]) for s in specs)


class Service(PriorService):
    def __init__(self,e,rates,pool,arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(e,rates,"mixed",arm)
        self.model = Model(pool,rates,e.host)
        if arm=="Shared":
            self.aware = self.optimize = True
            self.solver = Shared(e.host)
