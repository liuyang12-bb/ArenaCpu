"""Host-contract preview, guarded recovery bonus and CPU-first expansion filter.

The two scorers see exactly the same trial tables. Only the selected policy
controls the decision. Counterfactual scores and post-decision checks are logged
separately. No CPU allocation is written into Arena's tentative GPU tables.
"""
from collections import Counter
import gzip
import json
from math import ceil, fsum, isclose
from time import perf_counter

from task3_1_policy import arrival_winner
from task3_4_policy import EPS, Monitor, bonus, target_speed
from task3_5_preview import Preview

PREVIEW = ("preview", "combined", "fixed_ram")
PROTECT = ("protect", "combined", "fixed_ram")
CPU_FIRST = ("cpu_first", "combined", "fixed_ram")


def factor(pending, loss, projected, tail):
    if pending or loss > EPS:
        return 0.
    return min(1., projected / tail)


def dominated(before, after, shared_rate, same_ram_rate, own, net):
    """Only substitute a feasible CPU lift for a nonproductive expansion."""
    return (after["cards"] > before["cards"] and before["rate"] > max(shared_rate, same_ram_rate) + EPS
            and own <= EPS and net <= EPS)


def choose(values, candidates, excluded=()):
    return max((i for i, v in enumerate(values) if v is not None and i not in excluded),
               key=lambda i: (values[i], candidates[i][1]), default=None)


def p95(seq):
    return sorted(seq)[ceil(.95 * len(seq))-1] if seq else 0.


def layout(plan):
    return plan["gpu"], sorted(tuple(n[:2]) for n in plan["nodes"])


def same_contract(a, b):
    return layout(a) == layout(b) and all(
        abs(x[2]-y[2]) < EPS and abs(x[3]-y[3]) < EPS
        for x, y in zip(sorted(a["nodes"]), sorted(b["nodes"]), strict=True))


class Experiment(Monitor):
    def __init__(self, controller, name, log, trials):
        # All arms keep Recover's admission and accounting, including the arm
        # named "combined". In particular, no Task 3.4 admission veto is active.
        super().__init__(controller, "recover", log)
        self.arm, self.trials = name, trials
        self.use_dp, self.protect, self.cpu_first = name in PREVIEW, name in PROTECT, name in CPU_FIRST
        self.planner = Preview(controller, move_ram=name != "fixed_ram")
        self.col = int(self.use_dp) + 2 * int(self.protect)
        self.stats, self.errors = Counter(), Counter()
        self.pending, self.omitted = {}, {}
        self.times, self.scores = {}, Counter()
        self.reset_step()
        self.live = False

    def reset_step(self):
        self.current, self.dp_cache = None, {}
        self.rows, self.details, self.replacements = [], [], {}
        self.shared_arrivals, self.dp_arrivals = [], []

    def install(self, admissions):
        self.observe_retry(admissions)
        self.account()
        c = self.c
        self.shared, self.original_emit = c.evaluate, c.emit
        c.evaluate, c.emit = self.evaluate, self.record
        before, snapshot, stats = c.before_round, self.e.snapshot, c.stats

        def start():
            self.live = True
            self.start_cache = self.planner.stats()
            self.scores = Counter()
            self.horizon = None
            before()

        def execute(native):
            if not self.live:
                return snapshot(native)
            end = self.planner.stats()
            self.times[self.e.round] = dict(self.scores, **{k: end[k]-self.start_cache[k]
                 for k in ("solve_requests", "solves", "solver_wall_s", "evaluation_wall_s")})
            self.live = False
            # Validate the final committed placement before the original
            # allocator runs. These checks cannot affect candidate scores.
            table = c.ri.get_crs_table()
            plans = {j.uuid: (self.planner.placement(j.uuid, table),
                              self.planner.placement(j.uuid, table, shared=True))
                     for j in self.s.running_job_queue}
            result = snapshot(native)
            self.check(plans)
            self.pending.clear()
            self.omitted.clear()
            return result

        c.before_round = start
        self.e.snapshot = execute
        c.stats = lambda: dict(stats(), intervention=dict(self.counters), task35=dict(self.stats))

    def projected(self, uid):
        """Online projected JCT proxy using visible age and remaining service."""
        rec = self.e.records[uid]
        return ((self.e.round-rec["arrive_round"]) * self.e.interval +
                rec["remaining_iterations"] * rec["batch"] / target_speed(rec, self.c.host))

    def tail(self):
        if self.horizon is None:
            self.horizon = max(1., p95([self.projected(j.uuid) for j in self.s.running_job_queue]))
        return self.horizon

    def evaluate(self, uid, base, table, cache):
        start = perf_counter()
        if self.current is None:
            self.current = cache
        if self.current is not cache:
            raise ValueError("Unfinished scoring step")
        shared = self.shared(uid, base, table, cache)
        mid = perf_counter()
        trial = self.planner.evaluate(uid, base, table, self.dp_cache)
        self.scores["shared_s"] += mid-start
        self.scores["preview_s"] += perf_counter()-mid
        self.scores["candidates"] += 1
        try:
            return self.score_option(uid, base, table, shared, trial)
        finally:
            self.scores["scoring_s"] += perf_counter()-start

    def score_option(self, uid, base, table, shared, trial):
        if (shared is None) != (trial is None):
            raise ValueError("Preview changed availability of GPU rates")
        if shared is None:
            self.rows.append([None]*4)
            self.details.append(None)
            if not self.c.in_trial:
                self.shared_arrivals.append(None)
                self.dp_arrivals.append(None)
            return None
        n = len(self.rows)
        actual = trial if self.use_dp else shared
        after = self.planner.placement(uid, table)
        equal = self.planner.placement(uid, table, shared=True)
        info = dict(uid=uid, after=after, equal=equal)
        values = [shared[0], trial[0], shared[0], trial[0]]
        if not self.c.in_trial:
            self.shared_arrivals.append(shared)
            self.dp_arrivals.append(trial)
        else:
            before = self.planner.placement(uid, base)
            initial = self.planner.placement(uid, base, shared=True)
            if after["cards"] > before["cards"]:
                self.stats["expansions"] += 1
                # Isolate the CPU effect with the candidate's RAM held fixed.
                same_ram = [(a, w, s[2], ram) for (a, w, _, ram), s in zip(
                    before["nodes"], initial["nodes"], strict=True)]
                fixed = min(before["gpu_rate"], self.c.host.limit(self.e.records[uid], same_ram))
                if before["rate"] > max(initial["rate"], fixed) + EPS:
                    self.stats["cpu_lift"] += 1
                if dominated(before, after, initial["rate"], fixed, trial[1][uid], trial[0]):
                    self.replacements[n] = dict(index=n, job=self.e.records[uid]["job"],
                        before=before, after=after, shared_rate=initial["rate"], same_ram_rate=fixed,
                        net_s=trial[0], own_s=trial[1][uid])
                    self.stats["cpu_dominated"] += 1
                    if self.cpu_first:
                        self.stats["filtered"] += 1
                        self.omitted[uid] = before
            if uid in self.targets:
                target, credit = self.targets[uid], self.credit[uid]
                projected, tail = self.projected(uid), self.tail()
                pending = len(self.s.pending_job_queue)
                for k, (result, a, b) in enumerate(((shared, initial, equal), (trial, before, after))):
                    net, delta = result
                    own = delta[uid]
                    loss = fsum(-d for j, d in delta.items() if j != uid and d < 0)
                    raw = bonus(credit, target, a["rate"], b["rate"], own, net)
                    weight = factor(pending, loss, projected, tail)
                    values[k], values[k+2] = net+raw, net+raw*weight
                    if k == int(self.use_dp):
                        self.stats["option"] += 1
                        self.stats["protected_bonus"] += int(self.protect and raw > 0 and weight < 1)
                        info["option"] = dict(before=a, after=b, target_rate=target, credit_s=credit,
                            own_s=own, net_s=net, bonus_s=raw, applied_s=raw*weight if self.protect else raw,
                            peer_loss_s=loss, pending=pending, projected_s=projected, tail_s=tail,
                            factor=weight, filtered=self.cpu_first and n in self.replacements)
        self.rows.append(values)
        self.details.append(info)
        if self.cpu_first and n in self.replacements:
            return None
        return values[self.col], actual[1]

    def record(self, kind, **event):
        selected = event["selected"]
        old = event["arena"]
        unfiltered = unprotected = selected
        if kind == "arrival":
            uid = self.c.arrival.uuid
            shared = arrival_winner(self.shared_arrivals, old, uid)
            preview = arrival_winner(self.dp_arrivals, old, uid)
            expected = preview if self.use_dp else shared
        else:
            options = event["candidates"]
            if len(options) != len(self.rows):
                raise ValueError("Missing candidate score")
            def pick(col, exclude=False):
                return choose([r[col] for r in self.rows], options, self.replacements if exclude else ())
            shared, preview = pick(0), pick(1)
            unprotected = pick(int(self.use_dp), self.cpu_first)
            unfiltered = pick(self.col)
            expected = pick(self.col, self.cpu_first)
            original = choose([d["option"]["net_s"] if d and "option" in d else r[self.col]
                               for d, r in zip(self.details, self.rows)], options,
                              self.replacements if self.cpu_first else ())
            self.counters["changed_steps"] += int(original != selected)
            for i, d in enumerate(self.details):
                if d and "option" in d:
                    self.emit("option", d["uid"], selected=i == selected, previous=i == original,
                        step=self.c.counts["upgrade_steps"], original_pick=options[original][0] if original is not None else None,
                        final_pick=options[selected][0] if selected is not None else None, **d["option"])
        if selected != expected:
            raise ValueError("Inconsistent winner")
        job = None
        if selected is not None and self.details[selected] is not None:
            d = self.details[selected]
            job = self.e.records[d["uid"]]["job"]
            self.pending[d["uid"]] = d
        self.stats["trials"] += 1
        self.stats[kind] += 1
        self.stats["preview_changes"] += int(preview != shared)
        self.stats["guard_changes"] += int(unprotected != selected)
        self.stats["cpu_changes"] += int(unfiltered != selected)
        print(json.dumps(dict(round=self.e.round, kind=kind, job=job, selected=selected,
              shared_pick=shared, preview_pick=preview, unprotected_pick=unprotected,
              unfiltered_pick=unfiltered, cpu=list(self.replacements.values()), rows=self.rows),
              allow_nan=False, separators=(",", ":")), file=self.trials)
        self.reset_step()
        self.original_emit(kind, **event)

    def error(self, group, dp, equal, rate):
        self.errors[group] += 1
        for label, prediction in (("dp", dp), ("shared", equal)):
            err = abs(prediction["rate"] / rate-1)
            self.errors[group+"_"+label+"_ape"] += err
            self.errors[group+"_"+label+"_errors"] += int(err > EPS)

    def check(self, plans):
        active = self.e.host.limit.__self__
        for uid, (dp, equal) in plans.items():
            rec = self.e.records[uid]
            rate = rec["rate_iterations_per_s"] * rec["batch"]
            nodes = [active.contracts[rec["job"]]] if rec["job"] in active.contracts else equal["nodes"]
            if not same_contract(dp, dict(gpu=dp["gpu"], nodes=nodes)) or not isclose(rate, dp["rate"], rel_tol=1e-10):
                raise ValueError("Final trial quota or rate differs from execution")
            self.error("committed", dp, equal, rate)
            d = self.pending.get(uid)
            if d:
                self.error("selected", d["after"], d["equal"], rate)
                if layout(d["after"]) == layout(dp):
                    self.error("stable_layout", d["after"], d["equal"], rate)
            if uid in self.omitted:
                self.stats["filtered_live"] += 1
                if same_contract(dp, self.omitted[uid]):
                    self.stats["filtered_contract_kept"] += 1
                    if rate > equal["rate"] + EPS:
                        self.stats["filtered_faster"] += 1
        self.stats["selected_not_running"] += len(self.pending.keys()-plans.keys())

    def report(self, durations, out):
        with gzip.open(out/"timing.jsonl.gz", "wt", encoding="utf8") as log:
            for i, value in enumerate(durations):
                print(json.dumps(dict(round=i, schedule_s=value, decision=i in self.times,
                      **self.times.get(i, {})), separators=(",", ":")), file=log)
        timing = dict(rounds=len(durations), decisions=len(self.times), p95_s=p95(durations),
                      decision_p95_s=p95([durations[i] for i in self.times]))
        for k in ("solve_requests", "solves", "solver_wall_s", "evaluation_wall_s",
                  "candidates", "scoring_s", "shared_s", "preview_s"):
            values = [t.get(k, 0) for t in self.times.values()]
            timing[k] = sum(values)
            timing[k+"_p95"] = p95(values)
        return dict(policy=self.arm, counts=dict(self.stats), timing=timing, accuracy=dict(self.errors),
                    preview=self.planner.stats())
