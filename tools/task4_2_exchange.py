"""Paired upgrades under Arena's original placement, migration and commit path."""
from task4_1_exchange import Exchange,allowed
from task4_2_score import difference,layout


def kinds(arm):
    return {"cross":("htc",),"swap":("swap",),"balance":("swap","htc","grow"),
            "burst":("swap","htc","grow")}[arm]


def keep(offers,key,delta,who):
    if key not in offers or delta>offers[key][0]:
        offers[key]=(delta,who)


class Matching(Exchange):
    """Linear scan by (current type, destination type, width) rather than all job pairs."""

    def shortlist(self):
        p,s=self.p,self.s
        active=kinds(p.arm)
        table=p.ri.get_crs_table()
        table.refresh()
        supply,flips={},{}
        buyers=[]
        for j in s.running_job_queue:
            if j.uuid in self.busy:
                continue
            q=j.resource_quota
            g,n=q.gpu_type,q.gpu_num
            now=p.utility(j.uuid,g,n,q.locality)
            if now is None:
                continue
            if n>1 and "htc" in active:
                loc=q.locality[:len(q.locality)//2] if len(q.locality)>1 else [n//2]
                after=p.utility(j.uuid,g,n//2,loc)
                if after is not None and s._is_alloc_feasible(j,g,loc):
                    keep(supply,(g,n//2),after-now,j)
            if n>8:
                continue
            for dest in s.supported_gpu_types:
                # The upstream registry also lists devices absent from this topology.
                if dest not in table.by_type:
                    continue
                same=dest==g
                if (same and "grow" not in active) or (not same and s.disable_htc):
                    continue
                width=2*n if same else n
                loc=s._get_best_locality(width,dest)
                val=p.utility(j.uuid,dest,width,loc)
                if val is None:
                    continue
                delta=val-now
                if not same and "swap" in active:
                    keep(flips,(g,dest,n),delta,j)
                if delta>1e-12 and allowed("grow" if same else "htc",table.totals[dest],n,self.steps):
                    buyers.append((j,g,n,dest,delta))
        best=1e-12
        for j,g,n,dest,delta in buyers:
            for kind in active:
                if (kind=="grow")!=(g==dest):
                    continue
                offer=flips.get((dest,g,n)) if kind=="swap" else supply.get((dest,n))
                if not offer:
                    continue
                change,donor=offer
                candidate=(delta+change)/n
                if candidate>best:
                    best=candidate
                    self.candidate=(j,donor,kind,dest,n,table.totals[dest],table)
        self.ready=True

    def place(self,job,gpu,width,table,global_budget,local_budget):
        import scheduler as arena
        loc=self.s._get_best_locality(width,gpu)
        if not self.s._is_alloc_feasible(job,gpu,loc):
            return None
        item=arena.deepcopy_pickle(job)
        item.resource_quota=arena.ResourceQuota(job.uuid,width,gpu,loc)
        ok,_,_,_,remain,slots=self.s._migration_search(item,table,global_budget,local_budget,
                                                       is_clear_target_job_placement=True)
        return (slots,remain) if ok else None

    def propose(self,global_budget,local_budget):
        p,s=self.p,self.s
        job,donor,kind,dest,n,idle,base=self.candidate
        p.stats["pair_trials"]+=1
        trial=base.fork()
        source=job.resource_quota.gpu_type
        g,w,loc,nodes=s._get_job_rt_stat(donor.uuid,trial)
        if g!=dest or w!=(n if kind=="swap" else 2*n):
            raise ValueError("Invalid seller")
        middle=global_budget
        if kind=="swap":
            # The two jobs trade types. Both placements are charged against
            # the same remaining phase budget. Do not commit either half alone.
            if not s._clear_placement(job.uuid,trial):
                raise ValueError("Missing buyer")
            first=self.place(donor,source,n,trial,global_budget,local_budget)
            if first is None:
                return
            trial,middle=first
        else:
            s._update_crs_table_after_job_shrink(trial,list(nodes),loc,donor.uuid,n)
        width=2*n if kind=="grow" else n
        second=self.place(job,dest,width,trial,middle,local_budget)
        if second is None:
            return
        slots,remain=second
        for item,gpu,count in ((donor,source if kind=="swap" else dest,n),(job,dest,width)):
            actual,k,locality,where=s._get_job_rt_stat(item.uuid,slots,overwrite_job=item)
            if not where or (actual,k)!=(gpu,count) or not s._is_alloc_feasible(item,gpu,locality):
                return
        result=difference(layout(p,base),layout(p,slots))
        if not result or result[0]<=1e-12:
            p.stats["pair_preview_rejected"]+=1
            return
        gain,saved,individual=result
        if p.arm in ("balance","burst") and saved<=1e-9:
            p.stats["pair_time_rejected"]+=1
            return
        move=dict(round=p.e.round,kind=kind,donor=donor.alias,receiver=job.alias,gpu=dest,
                  source_gpu=source,cards=n,idle=idle,gain=gain,saved_s=saved,
                  donor_saved_s=individual[donor.uuid],receiver_saved_s=individual[job.uuid],
                  budget_before=global_budget,budget_mid=middle,budget_after=remain,
                  local_budget=local_budget,step=self.steps+2)
        self.proposal=(slots,move)
        return True,slots,gain/n,remain
