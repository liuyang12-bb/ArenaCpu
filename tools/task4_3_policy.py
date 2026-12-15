"""Queue-aware restart orders and an optional one-donor fit inside Arena's native pass."""
from functools import wraps
from hashlib import sha256
from math import fsum

from task4_2_policy import Adaptive
from task4_2_priority import reorder
from task4_3_release import Release


ARMS=("dynamic","release","joint")


def factor(seed,alias):
    token=f"task43:{seed}:{alias}".encode("utf8")
    return .7+.6*int.from_bytes(sha256(token).digest()[:8],"big")/(2**64-1)


def duration(work,top,host,profile,free,waiting):
    """Blend ideal ETA with the expected service time of a randomly available card."""
    if min(work,top,host,waiting)<=0 or not free or any(v<0 for v in free.values()):
        raise ValueError("Invalid restart state")
    idle=sum(free.values())
    pressure=waiting/(waiting+idle+1)
    supported=[(n+1,profile[key][0]) for g,n in sorted(free.items())
               if (key:=f"1_{g}_1_n_1_d") in profile]
    if not supported:
        raise ValueError("No supported one-card placement")
    expected=fsum(count*work/min(host,rate) for count,rate in supported)/sum(c for c,_ in supported)
    return (1-pressure)*work/min(top,host)+pressure*expected


def adapter(winner,seed):
    class Queue(Adaptive):
        def __init__(self,engine,arm,nodes,rates,out):
            super().__init__(engine,"balance",nodes,rates,out)
            self.label=arm
            self.variant=winner if arm=="noise" else arm
            if self.variant not in ARMS:
                raise ValueError("Unknown strategy")
            self.orders=[]
            self.release=Release(self) if self.variant in ("release","joint") else None

        def order(self):
            s=self.s
            waiting=len(s.pending_job_queue)
            dynamic=self.variant in ("dynamic","joint")
            free={}
            if dynamic:
                table=self.ri.get_crs_table()
                table.refresh()
                free={g:int(table.totals[g]) for g in self.planner.cards}
                self.stats["pressure_batches"]+=1
            def estimate(j):
                if dynamic:
                    top,work,_,host=self.values[j.uuid]
                    profile=self.rates[self.e.records[j.uuid]["model_key"]]
                    value=duration(work,top,host,profile,free,waiting)
                else:
                    value=self.priority(j)
                return value*(factor(seed,j.alias) if self.label=="noise" else 1.)
            scores={j.uuid:estimate(j) for j in s.pending_job_queue}
            queue=s.decision_queue
            before=[(j.alias,"active" if j.is_opportunism else "blocker" if j.is_blocker else "pending",
                     scores.get(j.uuid)) for j in queue]
            planned=reorder(queue,s.pending_job_queue,lambda j:scores[j.uuid])
            after=[j.alias for j in planned]
            self.orders.append(dict(round=self.e.round,before=before,after=after,free=free))
            self.stats["priority_batches"]+=1
            self.stats["priority_changed"]+=int([r[0] for r in before]!=after)
            queue[:]=planned

        def install(self):
            super().install()
            s=self.s
            if self.release:
                self.release.install()
            restart=s._pending_jobs_restart_trial

            @wraps(restart)
            def ranked(*args,**kwargs):
                if len(s.pending_job_queue)>1:
                    self.order()
                return restart(*args,**kwargs)
            s._pending_jobs_restart_trial=ranked

        def close(self):
            return dict(super().close(),arm=self.label,variant=self.variant,parent="balance",
                        orders=self.orders,releases=self.release.moves if self.release else [])
    return Queue
