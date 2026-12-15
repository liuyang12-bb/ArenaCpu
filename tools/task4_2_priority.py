"""Exploratory: keep Balance and prioritize short jobs within equal restart rights."""
from functools import wraps
from itertools import groupby


def reorder(queue,pending,key):
    """Preserve each blocker boundary and every opportunistic job position."""
    pending_ids={j.uuid for j in pending}
    if {j.uuid for j in queue if not j.is_opportunism}!=pending_ids:
        raise ValueError("Inconsistent decision queue")
    def group(job):
        return job.is_opportunism,job.is_blocker
    new=[]
    for (running,_),items in groupby(queue,group):
        block=list(items)
        new.extend(block if running else sorted(block,key=key))
    if len(new)!=len(queue) or any(group(x)!=group(y) or (x.is_opportunism and x is not y)
                                  for x,y in zip(queue,new)):
        raise ValueError("Changed eligibility or opportunism")
    return new


def adapter(original):
    class Priority(original):
        def __init__(self,engine,arm,nodes,rates,out):
            if arm!="priority":
                raise ValueError("Expected priority")
            super().__init__(engine,"balance",nodes,rates,out)
            self.orders=[]

        def install(self):
            super().install()
            s=self.s
            restart=s._pending_jobs_restart_trial

            @wraps(restart)
            def ranked(*args,**kwargs):
                if len(s.pending_job_queue)>1:
                    q=s.decision_queue
                    planned=reorder(q,s.pending_job_queue,self.priority)
                    records=[(j.alias,"active" if j.is_opportunism else "blocker" if j.is_blocker else "pending",
                              None if j.is_opportunism else self.priority(j)) for j in q]
                    self.orders.append(dict(round=self.e.round,before=records,after=[j.alias for j in planned]))
                    self.stats["priority_batches"]+=1
                    self.stats["priority_changed"]+=int(any(a is not b for a,b in zip(q,planned)))
                    q[:]=planned
                return restart(*args,**kwargs)
            s._pending_jobs_restart_trial=ranked

        def close(self):
            return dict(super().close(),arm="priority",parent="balance",orders=self.orders)

    return Priority
