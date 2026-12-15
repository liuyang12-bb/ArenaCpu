"""Online shrink decisions and progress-aware restoration for the Task 3.2 executor."""
from collections import Counter
import json
from math import ceil, fsum

import task3_2_retry as retry

EPS = 1e-8
ADMISSION = ("admit", "combined")
RECOVERY = ("recover", "combined")


def releases(current, demand, competition, predicted, interval):
    """Aggregate capacity proxy. A failed fit needs at least one release (fragmentation).
    Older jobs' outstanding widths are ahead of an optional upgrade, not a queued start.
    On departure that job's own unmet width disappears as well.
    """
    wait = restore = None
    for eta, cards, gap in sorted(predicted):
        current += cards
        competition -= gap
        if wait is None and current >= demand:
            wait = eta
        if current >= demand + competition:
            restore = eta
            break
    if wait is None:
        return None
    # Do not assume an immediate upgrade in the same pass as a new admission.
    return wait, max(wait + interval, restore or predicted_horizon(predicted, interval))


def predicted_horizon(predicted, interval):
    return max(row[0] for row in predicted) + interval


def paths(work, full, low, wait, restore, small_cost, full_cost):
    """Continuous time in seconds, speeds in samples/s. A completed job pays no switch."""
    if not (work > 0 and full > 0 and low > 0 and 0 <= wait <= restore):
        raise ValueError("Invalid work, rate or release forecast")
    early = min(work, max(0., restore - small_cost) * low)
    stay = small_cost + work / low
    upgrade = restore + full_cost + (work - early) / full if early < work else stay
    return dict(wait_s=wait, restore_s=restore, wait_finish_s=wait + full_cost + work / full,
                low_finish_s=stay, switch_finish_s=upgrade, shrink_finish_s=min(stay, upgrade),
                early_samples=early, small_charge_s=small_cost, full_charge_s=full_cost)


def bonus(credit, target, before, after, own, net):
    """Bound the priority adjustment. Never turn a nonpositive net gain positive."""
    if before >= target - EPS or after <= before + EPS:
        return 0.
    return max(0., min(credit, own, net))


def target_speed(rec, host):
    width = rec["requested_gpus"]
    ref = rec["batch"] * rec["input_iter"] / rec["reference_seconds"]
    return min(ref, host.limit(rec, [(None, width, width * host.cpu, width * host.ram)]))


def placement(c, uid, table):
    nodes = table.locations(uid)
    rec, engine = c.engine.records[uid], c.engine
    layout = tuple(table.counts[n][uid] for n in nodes)
    gpu = c.types[nodes[0]]
    sec = engine.gpu_time(c.model[uid], rec["batch"], gpu, layout)
    if not 0 < sec < 1e9:
        raise ValueError("Invalid candidate speed")
    alloc, cpu_bound = [], []
    for n, w in zip(nodes, layout):
        cap, alias = engine.capacity[n]
        cpu, mem = c.host.node_share(cap, sum(table.counts[n].values()), w)
        alloc.append((alias, w, cpu, mem))
        cpu_bound.append((alias, w, cap * c.host.cpu, mem))
    gpu_rate = rec["batch"] / sec
    host_rate = c.host.limit(rec, alloc)
    # Optimistic diagnostic bound only. The allocation itself always goes through ActiveHosts.
    ceiling = min(gpu_rate, c.host.limit(rec, cpu_bound))
    return dict(gpu=gpu, cards=sum(layout), nodes=alloc, gpu_rate=gpu_rate,
                host_rate=host_rate, rate=min(gpu_rate, host_rate), cpu_only_ceiling=ceiling,
                tune_s=engine.tune(sum(layout)))


def estimate(c, uid, plan, target):
    """Use only jobs in the currently visible queues. Never iterate over the trace ledger."""
    e, s = c.engine, c.sched
    rec = e.records[uid]
    width = rec["requested_gpus"]
    free = sum(n[0] for n in e.capacity.values())
    ahead = sum(j.resource_quota.gpu_num for j in s.pending_job_queue if j.uuid != uid)
    competition = 0
    predicted = []
    for job in s.running_job_queue:
        if job.uuid == uid:
            continue
        other = e.records[job.uuid]
        n = job.resource_quota.gpu_num
        free -= n
        gap = max(0, other["requested_gpus"] - n)
        competition += gap
        rate = other.get("rate_iterations_per_s")
        if rate and other["remaining_iterations"] > 0:
            seconds = other["remaining_iterations"] / rate + other["debt_s"]
            predicted.append((max(1, ceil(seconds / e.interval)) * e.interval, n, gap))
    eta = releases(free, width + ahead, competition, predicted, e.interval)
    if eta is None:
        return None
    result = paths(rec["remaining_iterations"] * rec["batch"], target, plan["rate"],
                   *eta, plan["tune_s"], e.tune(width))
    return dict(result, current_free=free, pending_cards=ahead, other_shortfall=competition,
                visible_releases=len(predicted))


class Monitor:
    def __init__(self, controller, name, log):
        self.c, self.e, self.s = controller, controller.engine, controller.sched
        self.name, self.log = name, log
        self.targets, self.credit, self.options = {}, {}, {}
        self.counters = Counter()
        self.seen = set()

    def emit(self, kind, uid, **data):
        rec = self.e.records[uid]
        self.counters[kind] += 1
        event = dict(kind=kind, round=self.e.round, job=rec["job"], requested=rec["requested_gpus"],
                     remaining_iterations=rec["remaining_iterations"], **data)
        print(json.dumps(event, separators=(",", ":"), allow_nan=False), file=self.log)

    def observe_retry(self, admissions):
        # Keep the original retry implementation responsible for quota restoration,
        # validation, budget and admission records. A veto looks like a failed trial
        # to that implementation, before it can commit, and is separately counted.
        e, c, s = self.e, self.c, self.s
        native = s._fit_one_job
        trial = {}

        def fit(crs_table, job, global_mgrt_num, local_mgrt_num):
            result = native(crs_table, job, global_mgrt_num, local_mgrt_num)
            uid = job.uuid
            rec = e.records[uid]
            restart = job in s.pending_job_queue
            if not trial:
                if not result[0]:
                    trial["original"] = job.resource_quota.gpu_num
                    self.emit("failed", uid, restart=restart, first=uid not in self.seen,
                              current=trial["original"], pending=len(s.pending_job_queue),
                              requested_gpu=job.resource_quota.gpu_type, reference=rec["reference_device_key"])
                    self.seen.add(uid)
                return result
            if not result[0]:
                return result
            _, table, _ = result
            gpu, cards, layout, nodes = s._get_job_rt_stat(uid, table, overwrite_job=job)
            if (not nodes or cards > trial["original"] // 2 or 4 * cards < rec["requested_gpus"]
                    or not s._is_alloc_feasible(job, gpu, layout)
                    or not 0 < e.gpu_time(job.model_name, job.batch_size, gpu, tuple(layout)) < 1e9):
                return result
            c.model[uid] = job.model_name
            plan = placement(c, uid, table)
            target = target_speed(rec, c.host)
            # A restart can contain temporary reservations. Never score or veto those.
            forecast = None if restart else estimate(c, uid, plan, target)
            prefer_wait = bool(forecast and forecast["shrink_finish_s"] > forecast["wait_finish_s"] + EPS)
            age = e.round - rec["arrive_round"]
            veto = self.name in ADMISSION and prefer_wait and age == 0 and not restart
            self.emit("offer", uid, restart=restart, age_rounds=age, target_rate=target, after=plan,
                      forecast=forecast, prefer_wait=prefer_wait, accepted=not veto)
            if veto:
                self.counters["veto"] += 1
                return False, None, global_mgrt_num
            trial["target"] = target
            return result

        s._fit_one_job = fit
        retry.install_retry(e, c, admissions)
        original = s._fit_one_job

        def attempt(crs_table, job, global_mgrt_num, local_mgrt_num):
            trial.clear()
            result = original(crs_table, job, global_mgrt_num, local_mgrt_num)
            if result[0] and trial:
                self.targets[job.uuid] = trial["target"]
                self.credit.setdefault(job.uuid, 0.)
            return result

        s._fit_one_job = attempt

    def account(self):
        e = self.e
        original = e.update

        def settle():
            work = {uid: e.records[uid]["remaining_iterations"] for uid in self.targets}
            result = original()
            for uid, old in work.items():
                rec = e.records[uid]
                remaining = rec["remaining_iterations"]
                target = self.targets[uid]
                desired = min(old * rec["batch"], target * e.interval)
                actual = (old - remaining) * rec["batch"]
                self.credit[uid] = max(0., self.credit[uid] + (desired - actual) / target)
                if remaining == 0:
                    del self.targets[uid], self.credit[uid]
            return result

        e.update = self.s._update_and_check_end = settle

    def score(self):
        c = self.c
        original, finish = c.evaluate, c.finish_step

        def evaluate(uid, base, table, cache):
            result = original(uid, base, table, cache)
            if not c.in_trial or uid not in self.targets or result is None:
                return result
            net, delta = result
            before, after = placement(c, uid, base), placement(c, uid, table)
            credit, target = self.credit[uid], self.targets[uid]
            b = bonus(credit, target, before["rate"], after["rate"], delta[uid], net)
            applied = b if self.name in RECOVERY else 0.
            self.options[len(c.candidates)] = (uid, dict(
                before=before, after=after, target_rate=target, credit_s=credit,
                own_s=delta[uid], net_s=net, bonus_s=b, applied_s=applied,
                peer_loss_s=fsum(-d for j, d in delta.items() if j != uid and d < 0),
                pending=len(self.s.pending_job_queue)))
            return net + applied, delta

        def finish_step(table=None):
            if self.options:
                def key(i):
                    gain, net = c.candidates[i][1:]
                    if i in self.options:
                        net = self.options[i][1]["net_s"]
                    return net, gain

                old = max((i for i, row in enumerate(c.candidates) if row[2] is not None), key=key)
                self.counters["changed_steps"] += int(old != c.winner)
                for i, (uid, details) in self.options.items():
                    self.emit("option", uid, selected=i == c.winner, previous=i == old,
                              step=c.counts["upgrade_steps"], original_pick=c.candidates[old][0],
                              final_pick=c.candidates[c.winner][0], **details)
                self.options.clear()
            return finish(table)

        c.evaluate, c.finish_step = evaluate, finish_step


def install(controller, name, admissions, log):
    monitor = Monitor(controller, name, log)
    monitor.observe_retry(admissions)
    monitor.account()
    monitor.score()
    stats = controller.stats
    controller.stats = lambda: dict(stats(), intervention=dict(monitor.counters))
