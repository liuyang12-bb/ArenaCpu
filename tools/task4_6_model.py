"""Task 4.6. Factorial changes to profiling support and host response only."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

import task2_9_simulate as execution
from task3_2_allocate import Planner as Quotas
from task3_8_plan import Planner as Targets, device
from task3_9_policy import Bridge
from task4_0_score import progress
from task4_2_policy import Adaptive


def selection(group, table):
    if group not in ("A", "B", "C", "D"):
        raise ValueError(group)
    if group in ("C", "D"):
        return {model: {d: v for d, v in row.items() if v[1] is True}
                for model, row in table.items()}
    return table


def relative_cap(nodes, rates, host, rec, allocations):
    """Actual candidate/layout speed times the worst per-GPU response on its hosts."""
    devices = {(nodes[n][0], w) for n, w, _, _ in allocations}
    if len(devices) != 1 or host.input_map != "cards":
        raise ValueError("Unsupported relative layout")
    gpu, width = next(iter(devices))
    count = len(allocations)
    key = f"{count}_{gpu}_{count}_n_{width}_d"
    rate = rates[rec["model_key"]][key][0]
    return rate * min(host.fraction(rec["template"], c/w, m/w) for _, w, c, m in allocations)


def factor(host, rec):
    return host.fraction(rec["template"], host.cpu, host.ram)


class RelativeAdaptive(Adaptive):
    """Keep the original scoring rule. Substitute the candidate-dependent response."""
    def utility(self, uid, gpu, width, loc):
        key = uid, gpu, width, len(loc), loc[0]
        if key in self.score_cache:
            return self.score_cache[key]
        rec = self.e.records[uid]
        ev = self.rates[rec["model_key"]].get(f"{len(loc)}_{gpu}_{len(loc)}_n_{loc[0]}_d")
        if not ev:
            return None
        top, work, _, _ = self.values[uid]
        old = self.alloc.get(rec["job"])
        fee = 0 if old and old[:2] == (gpu, width) else self.e.tune(width)
        result = progress(work, top, ev[0] * factor(self.e.host, rec), fee)
        self.score_cache[key] = result
        return result


def relative_choices(self, job):
    if self.policy != "shared":
        raise ValueError("Unexpected target planner")
    mk, t = job["model_key"], job["template"]
    if (mk, t) not in self.demand:
        from task3_8_plan import WIDTHS, Offer
        f = self.catalog["templates"][t]["fractions"][self.catalog["cpu_per_gpu"].index(self.cpu)][0]
        options = []
        for g, cap in self.capacity.items():
            for n in WIDTHS:
                if n <= self.cards[g]:
                    ev = self.rates[mk].get(device(g, n, cap))
                    if ev:
                        options.append(Offer(g, n, self.cpu, 1, ev[0]*f))
        top = max(self.rates[mk][d][0] for g in self.capacity
                  if (d := device(g, 1, self.capacity[g])) in self.rates[mk])
        self.demand[mk, t] = options, top
    return self.demand[mk, t]


@contextmanager
def install(group, nodes, rates):
    """Intercept lookups before any caches, including the initial reference calculation."""
    relative = group in ("B", "D")
    strict = group in ("C", "D")
    history = Counter()
    make = execution.make_records
    start = Bridge.start
    rate = Quotas.rate

    def records(trace, scheduler, scale, catalog, percent, seed, supply, legacy):
        db = scheduler.db_querier
        query = db.query_db
        from db_querier import INFEASIBLE_THR, SCHEDULING_INTERVAL

        def restricted(query_cfgs, force_opt=False):
            q = query_cfgs
            if not q.only_opt:
                raise ValueError("Unexpected non-optimal profile lookup")
            mk = f"{q.model_name}_{q.param_num}_{q.batch_size}"
            k = q.num_hosts
            dk = f"{k}_{q.gpu_type}_{k}_n_{q.num_devices_per_host}_d"
            t = db.prof_db["optimal"].get(mk, {}).get(dk)
            direct = bool(t and 0 < t <= SCHEDULING_INTERVAL)
            if strict and not direct:
                history["blocked"] += 1
                db._all_event_count += 1
                return False, INFEASIBLE_THR, None
            result = query(q, force_opt)
            source = ("direct" if direct else "fallback") if result[0] else "unavailable"
            history[source] += 1
            return result

        db.query_db = restricted
        result = make(trace, scheduler, scale, catalog, percent, seed, 1.0 if relative else supply, legacy)
        if any(r["reference_source"] != "requested_official_exact" or
               not rates[r["model_key"]][r["reference_device_key"]][1] for r in result.values()):
            raise ValueError("A request has no direct evidence")
        return result

    def limit(self, record, allocations):
        return relative_cap(nodes, rates, self, record, allocations)

    def quota_rate(self, spec, cpu, ram):
        width, template, _, gpu = spec
        # The legacy planner multiplies its third field by width. Its lookup,
        # integer knapsack, reference option and tie breaking are left unchanged.
        return rate(self, (width, template, gpu / width, gpu), cpu, ram)

    def begin(self):
        start(self)
        for uid, (top, work, weight, _) in self.values.items():
            self.values[uid] = top, work, weight, top * factor(self.e.host, self.e.records[uid])

    with ExitStack() as stack:
        stack.enter_context(patch.object(execution, "make_records", records))
        if relative:
            for cls, name, method in ((execution.HostModel, "limit", limit), (Quotas, "rate", quota_rate),
                                      (Targets, "choices", relative_choices), (Bridge, "start", begin)):
                stack.enter_context(patch.object(cls, name, method))
        yield history
