"""One launch pass over the three effective priority levels at each scheduling event."""
from itertools import groupby
from task3_1_audit import require


def scan(ready,levels,mode,score,attempt,limit):
    """Operate on FIFO names. A failed head closes lower levels for this event."""
    require(mode in ("fifo","backfill","short") and len(ready)==len(set(ready)),"Invalid queue")
    attempts=[]
    blocked=False
    for level,group in groupby(sorted(ready,key=levels.get),key=levels.get):
        if blocked:
            return attempts,"blocked"
        jobs=list(group)
        if mode=="short":
            jobs.sort(key=score)
        for i in range(len(jobs)):
            stop=limit()
            if stop:
                return attempts,stop
            job=jobs[i]
            ok=bool(attempt(job))
            attempts.append([job,ok])
            if not ok and not blocked:
                blocked=True
                if mode=="backfill":
                    jobs[i+1:]=sorted(jobs[i+1:],key=score)
    return attempts,"empty"


class Launch:
    def __init__(self,engine,initial,period,mode,policy):
        self.engine=engine
        self.s=engine.scheduler
        self.initial,self.period,self.mode,self.policy=initial,period,mode,policy
        self.events=[]

    def install(self):
        # Wrap these methods with the original trace recorder *after* replacing them.
        self.s._pending_jobs_restart_trial=self.retry
        self.s._fit_new_jobs=self.arrival

    def retry(self):
        if not self.s.submit_init_job_queue:
            self.launch()

    def arrival(self):
        s=self.s
        before=s.resource_interface.get_crs_table()
        self.launch()
        s._running_jobs_upgrade_trial()
        s._eliminate_unnecessary_suspend_resume(before)

    def launch(self):
        import scheduler as arena
        s,e=self.s,self.engine
        t=e.round
        require(not self.events or self.events[-1]["round"]<t,"Duplicate queue event")
        fresh={j.alias for j in s.submit_init_job_queue}
        jobs=[*s.pending_job_queue,*s.submit_init_job_queue]
        by_name={j.alias:j for j in jobs}
        arrival={j.alias:e.records[j.uuid]["arrive_round"] for j in jobs}
        require(len(jobs)==len(by_name) and all(r<=t for r in arrival.values()),"Wrong ready set")
        ready=sorted(by_name,key=lambda name:(arrival[name],name))
        levels={name:max(1,self.initial[name]-(t-arrival[name])//self.period) for name in ready}
        require(all(not j.is_opportunism and not j.is_blocker for j in jobs) and
                {j.alias for j in s.decision_queue}==set(ready)-fresh,"Conflicting borrow or missing job")
        if jobs:
            budget,locals_=s._get_migration_num_bound(jobs)
        resumed=0
        def limit():
            if len(s.running_job_queue)>=128:
                return "capacity"
            if resumed>=arena.MAX_RESTART_TRIAL_NUM:
                return "limit"
            return None

        def try_job(name):
            nonlocal budget,resumed
            j=by_name[name]
            table=s.resource_interface.get_crs_table()
            feasible,plan,left=s._fit_one_job(table,j,budget,locals_[j.uuid])
            if not feasible:
                return False
            require(0<=left<=budget,"Launch budget overflow")
            budget=left
            if name in fresh:
                j.update_status(arena.JOB_RUNNING_STATUS)
                s.running_job_queue.append(j)
            else:
                s._restart_one_pending_job(j)
                resumed+=1
            s.resource_interface.apply_sched(plan)
            s._update_run_jobs(plan)
            return True

        def score(name):
            return self.policy.priority(by_name[name])
        attempts,stop=scan(ready,levels,self.mode,score,try_job,limit)
        started={name for name,ok in attempts if ok}
        for name in ready:
            if name in fresh and name not in started:
                j=by_name[name]
                j.update_status(arena.JOB_PENDING_STATUS)
                s.pending_job_queue.append(j)
                s.decision_queue.append(j)
        require({j.alias for j in s.pending_job_queue}==set(ready)-started,"Pending state mismatch")
        self.events.append(dict(round=t,ready=ready,levels=[levels[j] for j in ready],
                                attempts=attempts,stop=stop))
