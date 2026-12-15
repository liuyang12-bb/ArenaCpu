"""A single bounded alternative inside Arena's own pending-restart fit.

Arena retains the restart order, scan limit, migration search, commit, queue
transitions, slot reconciliation and final execution charges. A successful
original fit competes only if it changes an incumbent's type or card count.
"""
from collections import Counter, defaultdict
from functools import wraps
from math import fsum, isclose, isfinite
from unittest.mock import patch

from task3_9_slots import LIMITS, RESTART, check, occupancy
from task4_0_score import PERIOD, progress
from task4_2_score import difference, layout


def depth(request, width, change_type):
    """One donor halving, the receiver's halvings and optionally one HTC."""
    halvings = request.bit_length() - width.bit_length()
    return 1 + halvings + int(change_type)


def compare(old, new, receiver, fallback):
    """Price all co-tenants. A failed native fit defers the same launch by one round."""
    if not new or not old or receiver not in new:
        return None
    if not fallback:
        return difference(old, new)
    remaining = dict(new)
    work, single, rate, fee = remaining.pop(receiver)
    delta = difference(old, remaining)
    if delta is None:
        return None
    gain, _, times = delta
    # The same startup charge applies to both alternatives. Only the start
    # time differs. This is a forecast, never a credit to the service ledger.
    times[receiver] = PERIOD
    return gain + progress(work, single, rate, fee), fsum(times.values()), times


class Release:
    def __init__(self, policy):
        self.p, self.s = policy, policy.s
        self.moves = []

    def changes(self, native):
        """Exclude all preemption comparisons, including partial overwrites."""
        n = 0
        native.refresh()
        for j in self.s.running_job_queue:
            ns = native.locations(j.uuid)
            if not ns:
                return 0
            # A partial overwrite can leave a non-power-of-two interim count.
            # Never pass that intermediate state into Arena's runtime-stat API.
            g = self.p.ri.node_pool[ns[0]].gpu_type
            w = sum(native.counts[node][j.uuid] for node in ns)
            q = j.resource_quota
            if (g,w) != (q.gpu_type,q.gpu_num):
                if j.is_opportunism:
                    return 0
                n += 1
        return n

    def select(self, job, base):
        """Screen in linear time and send *one* candidate to Arena's placement search."""
        p, s = self.p, self.s
        q = job.resource_quota
        best = choice = None
        offers = {}
        base.refresh()
        for donor in s.running_job_queue:
            if donor.is_opportunism or donor.uuid not in self.prior or donor.uuid in self.busy:
                continue
            d = donor.resource_quota
            g, half = d.gpu_type, d.gpu_num//2
            if half not in (1,2,4,8) or (s.disable_htc and g != q.gpu_type):
                continue
            free = base.totals[g]
            if free >= min(4,q.gpu_num):
                continue
            loc = d.locality[:len(d.locality)//2] if len(d.locality)>1 else [half]
            before = p.utility(donor.uuid,g,2*half,d.locality)
            after = p.utility(donor.uuid,g,half,loc)
            if before is None or after is None or not s._is_alloc_feasible(donor,g,loc):
                continue
            for n in (1,2,4):
                if n > q.gpu_num or not free < n <= free+half:
                    continue
                cost = depth(q.gpu_num,n,g!=q.gpu_type)
                if cost > self.limit:
                    continue
                if (g,n) not in offers:
                    target = s._get_best_locality(n,g)
                    offers[g,n] = (p.utility(job.uuid,g,n,target)
                                   if s._is_alloc_feasible(job,g,target) else None)
                value = offers[g,n]
                if value is None:
                    continue
                key = (value + after - before, n-half, -cost)
                if best is None or key > best:
                    choice = donor, g, half, n, free, cost
                    best = key
        return choice

    def attempt(self, job, native, budget, local):
        import scheduler as arena
        p, s = self.p, self.s
        # Do not release to jobs suspended in this very pass. Never shrink an
        # opportunistic owner as Arena would interpret that as a preemption.
        if job.uuid in self.prior or job.uuid in self.busy or job not in s.pending_job_queue:
            return native
        ok, previous, _ = native
        changes = self.changes(previous) if ok else 0
        if ok and not changes:
            return native
        # Use real free slots only, not the recoloured reservations for blockers.
        base = p.ri.get_crs_table()
        choice = self.select(job,base)
        if choice is None:
            return native
        donor, g, half, n, free, cost = choice
        trial = base.fork()
        gd, w, loc, ns = s._get_job_rt_stat(donor.uuid,trial)
        check(ns and (gd,w)==(g,2*half), "Inconsistent release donor")
        s._update_crs_table_after_job_shrink(trial,list(ns),loc,donor.uuid,half)
        item = arena.deepcopy_pickle(job)
        item.resource_quota = arena.ResourceQuota(job.uuid,n,g,s._get_best_locality(n,g))
        p.stats["release_trials"] += 1
        placed, _, _, _, remain, slots = s._migration_search(
            item,trial,budget,local,is_clear_target_job_placement=True)
        check(0 <= remain <= budget and budget-remain <= local, "Release migration debit")
        if not placed:
            p.stats["release_infeasible"] += 1
            return native
        for j, width in ((donor,half),(item,n)):
            gpu, count, loc, ns = s._get_job_rt_stat(j.uuid,slots,overwrite_job=j)
            if not ns or (gpu,count)!=(g,width) or not s._is_alloc_feasible(j,gpu,loc):
                p.stats["release_infeasible"] += 1
                return native
        result = compare(layout(p,previous if ok else base),layout(p,slots),job.uuid,not ok)
        if not result or not result[0] > 1e-12:
            p.stats["release_preview_rejected"] += 1
            return native
        gain, saved, times = result
        if not saved > 1e-9:
            p.stats["release_time_rejected"] += 1
            return native
        q = job.resource_quota
        other = fsum(x for uid,x in times.items() if uid not in (donor.uuid,job.uuid))
        move = dict(round=p.e.round,kind="replace" if ok else "fallback",step=self.step+1,
                    donor=donor.alias,receiver=job.alias,gpu=g,source_gpu=q.gpu_type,cards=half,
                    width=n,request=q.gpu_num,idle=free,depth=cost,native_changes=changes,
                    budget_before=budget,budget_after=remain,local_budget=local,gain=gain,
                    saved_s=saved,donor_saved_s=times[donor.uuid],receiver_saved_s=times[job.uuid],
                    others_saved_s=other)
        self.pending = slots, move, donor.uuid, job.uuid
        return True, slots, remain

    def install(self):
        import scheduler as arena
        import os
        p, s = self.p, self.s
        check(not s.disable_scaling and arena.MAX_RESTART_TRIAL_NUM == LIMITS["restarts"],
              "Unexpected Arena restart settings")
        original = s._pending_jobs_restart_trial

        @wraps(original)
        def restart(overwrite_restart_trial_num=0):
            if not s.pending_job_queue:
                return original(overwrite_restart_trial_num)
            cap = overwrite_restart_trial_num if overwrite_restart_trial_num > 0 else arena.MAX_RESTART_TRIAL_NUM
            check(cap <= LIMITS["restarts"], "Increased restart limit")
            self.limit = 2 if len(s.running_job_queue)>150 else 3
            override = os.environ.get("DOWNGRADE_MAX_DEPTH","none")
            if override != "none":
                self.limit = min(self.limit,int(override))
            self.step, self.pending, self.busy = 0, None, set()
            self.prior = {uid for row in p.prior_slots.values() for uid in row.values() if uid}
            fit, apply = s._fit_one_job, p.ri.apply_sched

            def alternative(crs_table,job,global_mgrt_num,local_mgrt_num):
                check(self.pending is None and self.step < cap, "Uncommitted release or excess restart")
                result = fit(crs_table,job,global_mgrt_num,local_mgrt_num)
                return self.attempt(job,result,global_mgrt_num,local_mgrt_num)

            def commit(crs_table):
                check(self.step < cap, "Restart limit exceeded")
                if self.pending:
                    check(self.pending[0] is crs_table, "Different restart committed")
                status = apply(crs_table)
                self.step += 1
                if self.pending:
                    _, move, donor, receiver = self.pending
                    self.moves.append(move)
                    self.busy.update((donor,receiver))
                    p.stats["release_commits"] += 1
                    p.stats["release_"+move["kind"]] += 1
                    p.stats["release_cards"] += move["cards"]
                    self.pending = None
                return status

            with patch.object(s,"_fit_one_job",alternative), patch.object(p.ri,"apply_sched",commit):
                result = original(overwrite_restart_trial_num)
                check(self.pending is None, "Missing release commit")
                return result

        s._pending_jobs_restart_trial = restart


COUNTS = ("release_trials","release_commits","release_fallback","release_replace","release_cards",
          "release_preview_rejected","release_time_rejected","release_infeasible")


def verify(moves, stats, decisions, jobs, nodes):
    """Check restart actions against independently captured physical phases."""
    check(isinstance(moves,list), "Invalid release log")
    out = {k:stats.get(k,0) for k in COUNTS}
    check(all(type(v) is int and v>=0 for v in out.values()), "Invalid release counts")
    blocks = defaultdict(list)
    last = -1
    for x in moves:
        check(isinstance(x,dict), "Invalid release record")
        for k in ("round","step","request","cards","width","depth","native_changes","idle",
                  "budget_before","budget_after","local_budget"):
            check(type(x.get(k)) is int, "Invalid release field "+k)
        check(x["round"] >= last and x["round"] > 0, "Out of order restart")
        last = x["round"]
        blocks[last].append(x)
    rounds = len(blocks)
    capacities = Counter()
    for g,n in nodes.values():
        capacities[g] += n
    searches = 0
    for decision in decisions:
        phases = [p["counts"] for p in decision["phases"] if p["name"]==RESTART]
        if not phases:
            continue
        check(len(phases)==1 and decision["limits"]==LIMITS, "Invalid restart phase")
        phase = Counter(phases[0])
        searches += phase["searches"]
        group = blocks.pop(decision["round"],[])
        if not group:
            continue
        check(len(group) <= phase["commits"] <= phase["resets"] <= LIMITS["restarts"]
              and phase["searches"] >= phase["commits"]+len(group), "Invalid restart count")
        old = occupancy(decision["before"],nodes,"release before ")
        new = occupancy(decision["after"],nodes,"release after ")
        used, step = set(), 0
        for x in group:
            a,b = x["donor"],x["receiver"]
            check(a!=b and a in old and b not in old and all(j in new and j in jobs and j not in used
                  and jobs[j]["arrive_round"]<x["round"] for j in (a,b)), "Invalid release roles")
            used.update((a,b))
            g,src,n,w,q = (x[k] for k in ("gpu","source_gpu","cards","width","request"))
            check(g in capacities and src in capacities and n in (1,2,4,8) and q in (1,2,4,8,16)
                  and w in (1,2,4) and w<=q and 0<=x["idle"]<w<=x["idle"]+n
                  and capacities[g]>=2*n+x["idle"] and x["depth"]==depth(q,w,g!=src)<=3,
                  "Invalid release geometry")
            check(step < x["step"] <= phase["commits"], "Invalid release step")
            step = x["step"]
            before,after,local = (x[k] for k in ("budget_before","budget_after","local_budget"))
            check(before==LIMITS["global_eta"] and local==LIMITS["local_eta"]
                  and 0<=before-after<=min(local,phase["peak_pass_debit"],phase["peak_iterations"]),
                  "Invalid release search debit")
            for key in ("gain","saved_s","donor_saved_s","receiver_saved_s","others_saved_s"):
                check(type(x.get(key)) in (int,float) and isfinite(x[key]), "Invalid release score")
            check(x["gain"]>1e-12 and x["saved_s"]>1e-9 and isclose(x["saved_s"],
                  fsum(x[k+"_saved_s"] for k in ("donor","receiver","others")),abs_tol=1e-8),
                  "Unprofitable release")
            check((x["kind"]=="fallback" and x["native_changes"]==0 and x["receiver_saved_s"]==PERIOD)
                  or (x["kind"]=="replace" and 1<=x["native_changes"]<=3), "Invalid release mode")
    check(not blocks, "Release outside restart")
    check(out["release_commits"]==len(moves) and out["release_cards"]==sum(x["cards"] for x in moves)
          and all(out["release_"+k]==sum(x["kind"]==k for x in moves) for k in ("fallback","replace"))
          and len(moves)+sum(out[k] for k in COUNTS[-3:])==out["release_trials"]
          and 2*out["release_trials"]<=searches, "Inconsistent release counts")
    return dict(out,release_rounds=rounds,release_gain_sum=fsum(x["gain"] for x in moves),
                release_saved_s=fsum(x["saved_s"] for x in moves),
                release_budget_spent=sum(x["budget_before"]-x["budget_after"] for x in moves))
