"""Task 3.1 online reranking of the pinned Arena Crius scheduler's feasible plans.

Execution retains its own HostModel and its own timing and accounting. No
offline scores, future arrivals or completion times are inputs to the policy.
"""
from collections import Counter
from math import fsum
import json

EPS = 1e-8
POLICIES = ("idle", "gpu_norm", "host_aware", "host_upgrade", "host_arrival")


def arrival_winner(scores, incumbent, job):
    """A replacement must not reduce any peer's progress vs Arena's fit."""
    base = scores[incumbent]
    if base is None:
        return incumbent
    best = incumbent
    for i, option in enumerate(scores):
        if option is None or option[0] <= scores[best][0] + EPS:
            continue
        if all(peer == job or option[1].get(peer, 0.) + EPS >= base[1].get(peer, 0.)
               for peer in option[1].keys() | base[1].keys()):
            best = i
    return best


class Rerank:
    def __init__(self, engine, policy, decisions):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.engine, self.policy, self.stream = engine, policy, decisions
        self.sched = engine.scheduler
        self.ri = self.sched.resource_interface
        self.counts = Counter()
        host = engine.host
        if host.policy != "share" or host.input_map != "cards" or self.sched.verbose:
            raise ValueError("Expected nonverbose Arena with per-card shared resources")
        # Keep the scorer's host lookup counts separate from actual execution.
        self.host = type(host)(host.catalog, host.policy, host.cpu, host.ram, host.input_map)
        self.types = {n: obj.gpu_type for n, obj in self.ri.node_pool.items()}
        self.in_trial = False
        self.in_arrival = False
        self.base = None
        self.model = {}
        self.previous = None

    def before_round(self):
        # Query the committed state before any arrival, release or upgrade.
        self.previous = self.ri.get_crs_table()
        for queue in (self.sched.running_job_queue, self.sched.pending_job_queue,
                      self.sched.submit_init_job_queue):
            self.model.update((job.uuid, job.model_name) for job in queue)

    def stats(self):
        return dict(self.counts, prediction_host_lookups=dict(self.host.lookups))

    def emit(self, kind, **event):
        self.stream.write(json.dumps(dict(round=self.engine.round, kind=kind, **event),
                                     separators=(",", ":"), allow_nan=False) + "\n")

    def progress(self, uid, table):
        """One-interval progress in seconds of the job's reference GPU service."""
        nodes = table.locations(uid)
        if not nodes:
            return 0.
        rec = self.engine.records[uid]
        gpu = self.types[nodes[0]]
        layout = tuple(table.counts[n][uid] for n in nodes)
        if len(set(layout)) != 1 or any(self.types[n] != gpu for n in nodes):
            raise ValueError("Unexpected heterogeneous job placement")
        batch = rec["batch"]
        sec = self.engine.gpu_time(self.model[uid], batch, gpu, layout)
        if not 0 < sec < 1e9:
            return None
        key = f"{len(layout)}_{gpu}_{len(layout)}_n_{layout[0]}_d"
        self.counts["predicted_exact" if (rec["model_key"], key) in self.engine.exact
                    else "predicted_native_fallback"] += 1
        rate = batch / sec
        if self.policy != "gpu_norm":
            alloc = []
            for n, width in zip(nodes, layout):
                used = sum(table.counts[n].values())
                cpu, ram = self.host.node_share(self.engine.capacity[n][0], used, width)
                alloc.append((n, width, cpu, ram))
            rate = min(rate, self.host.limit(rec, alloc))
        moved = any(slot["used_job_id"] == uid and slot != self.previous.get(n)[g]
                    for n in nodes for g, slot in table.get(n).items())
        cost = self.engine.tune(sum(layout)) if moved else rec["debt_s"]
        reference = batch * rec["input_iter"] / rec["reference_seconds"]
        return min(rec["remaining_iterations"] * batch,
                   rate * max(0, self.engine.interval - cost)) / reference

    def evaluate(self, uid, base, table, cache):
        if self.policy == "idle":
            idle = min(1 - sum(table.counts[n].values()) / self.engine.capacity[n][0]
                       for n in table.locations(uid))
            return idle, {}
        # Include migrations and every neighbour exposed to changed occupancy.
        table.refresh()
        base.refresh()
        affected = {uid}
        for n, row in table.items():
            if row != base.get(n):
                affected.update(base.counts[n])
                affected.update(table.counts[n])
        delta = {}
        for j in affected:
            if j not in cache:
                cache[j] = self.progress(j, base)
            if not table.locations(j):
                raise ValueError("Unexpected eviction in feasible option")
            after = self.progress(j, table)
            if after is None or cache[j] is None:
                self.counts["unrated_candidates"] += 1
                return None
            delta[j] = after - cache[j]
        return fsum(delta.values()), delta

    def install_arrival(self):
        fit, show = self.sched._fit_one_job, self.sched._print_modification

        def select(idx, fsb_plans, crs_table):
            if not self.in_arrival:
                return show(idx, fsb_plans, crs_table)
            uid = self.arrival.uuid
            self.counts["arrival_accepted"] += 1
            if len(fsb_plans) > 1:
                self.counts["arrival_multiple"] += 1
                cache = {}
                scores = [self.evaluate(uid, crs_table, p.crs_table, cache) for p in fsb_plans]
                chosen = arrival_winner(scores, idx, uid)
                self.counts["arrival_changed"] += chosen != idx
                self.emit("arrival", job=self.arrival.alias, arena=idx, selected=chosen,
                          scores=[s[0] if s is not None else None for s in scores])
                if chosen != idx:
                    # The upstream fit reads its selected list element after
                    # the diagnostic call. Keep the plan and its budget paired.
                    fsb_plans[idx], fsb_plans[chosen] = fsb_plans[chosen], fsb_plans[idx]
            return show(idx, fsb_plans, crs_table)

        def choose(crs_table, job, *args, **kwargs):
            if job in self.sched.pending_job_queue:
                return fit(crs_table, job, *args, **kwargs)
            self.counts["arrival_attempts"] += 1
            self.in_arrival, self.arrival = True, job
            self.model[job.uuid] = job.model_name
            try:
                return fit(crs_table, job, *args, **kwargs)
            finally:
                self.in_arrival = False

        self.sched._print_modification = select
        self.sched._fit_one_job = choose

    def start_step(self):
        self.base = self.ri.get_crs_table()
        self.cache, self.candidates = {}, []
        self.winner = self.rank = self.winner_table = None
        self.counts["upgrade_steps"] += 1

    def finish_step(self, table=None):
        if table is not self.winner_table:
            raise RuntimeError("Arena applied a different upgrade than the policy ranked first")
        if self.candidates:
            arena = max(range(len(self.candidates)), key=lambda i: self.candidates[i][1])
            self.counts["upgrade_with_options"] += 1
            self.counts["upgrade_multiple"] += len(self.candidates) > 1
            self.counts["upgrade_stopped"] += self.winner is None
            self.counts["upgrade_changed_target"] += self.winner is not None and self.winner != arena
            self.counts["upgrade_applied"] += self.winner is not None
            nodes = [] if table is None else [
                [self.engine.capacity[n][1], table.counts[n][self.uid]]
                for n in table.locations(self.uid)]
            self.emit("upgrade", arena=arena, selected=self.winner, candidates=self.candidates,
                      nodes=nodes)
        self.base = self.winner_table = None

    def install_upgrade(self):
        trial, search = self.sched._running_jobs_upgrade_trial, self.sched._job_upgrade_search
        apply = self.ri.apply_sched

        def run(*args, **kwargs):
            self.in_trial = True
            try:
                result = trial(*args, **kwargs)
                if self.base is not None:
                    self.finish_step()
                return result
            finally:
                self.in_trial = False

        def choose(target_job, global_mgrt_num, local_mgrt_num):
            if not self.in_trial:
                raise RuntimeError("Unexpected upgrade outside Crius upgrade pass")
            if self.base is None:
                self.start_step()
            result = search(target_job, global_mgrt_num, local_mgrt_num)
            ok, table, gain, budget = result
            if not ok:
                return result
            uid = target_job.uuid
            gpu, _, layout, _ = self.sched._get_job_rt_stat(uid, table, overwrite_job=target_job)
            # Reproduce the native eligibility check before logging the original
            # winner on this state. Arena rechecks the winner before committing.
            if not self.sched._is_alloc_feasible(target_job, gpu, layout):
                self.counts["upgrade_infeasible"] += 1
                return False, None, 0., global_mgrt_num
            option = self.evaluate(uid, self.base, table, self.cache)
            score = option[0] if option is not None else None
            self.candidates.append([target_job.alias, gain, score])
            self.counts["upgrade_candidates"] += 1
            if score is None or (self.policy != "idle" and score <= EPS):
                self.counts["upgrade_rejected"] += 1
                return False, None, 0., global_mgrt_num
            # Arena only compares the returned gains with >. Supply monotonically
            # increasing record ranks to implement the lexicographic tie break.
            rank = (score, gain)
            if self.rank is not None and rank <= self.rank:
                return False, None, 0., global_mgrt_num
            self.rank, self.winner, self.winner_table = rank, len(self.candidates) - 1, table
            self.uid = uid
            return True, table, len(self.candidates), budget

        def commit(crs_table):
            if self.in_trial:
                self.finish_step(crs_table)
            return apply(crs_table)

        self.sched._running_jobs_upgrade_trial = run
        self.sched._job_upgrade_search = choose
        self.ri.apply_sched = commit


def install(engine, policy, decisions):
    rerank = Rerank(engine, policy, decisions)
    if policy != "host_upgrade":
        rerank.install_arrival()
    if policy != "host_arrival":
        rerank.install_upgrade()
    return rerank
