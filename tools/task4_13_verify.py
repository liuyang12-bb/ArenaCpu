"""Independent replay checks for the five Task 4.13 loader budgets. No simulator calls."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from math import log
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from task2_8_prepare import digest, read_json
from task3_1_audit import require
import task4_10_audit as legacy
from task4_11_verify import CAP, COUNTS, Rates, best, close, readers


POOLS = {.125: "eighth", .25: "quarter", .375: "three_eighths", .5: "half", 1.: "one"}
SEED_LOCK = Lock()


class BudgetRates(Rates):
    """Keep the 4.11 candidate inventory, rank reader and discrete CPU floor checks."""
    def __init__(self, base, beta):
        require(beta in POOLS, "unsupported loader budget")
        super().__init__(base, scalar=False)
        self.beta = beta
        self.ratio = beta/6

    @lru_cache(maxsize=65536)
    def scores(self, route, model, template, gpu, quotas):
        require(route == "ends", "non-default input contract")
        hosts, width = len(quotas), quotas[0][0]
        dk = f"{hosts}_{gpu}_{hosts}_n_{width}_d"
        scalar, exact = self.rates[model][dk]
        fraction = 1.
        for w, c, m in quotas:
            i = bisect_right(self.host["cpu_per_gpu"], c/w+1e-9)-1
            j = bisect_right(self.host["ram_gb_per_gpu"], m/w+1e-9)-1
            require(width == w and min(i, j) >= 0, "unsupported host budget")
            fraction = min(fraction, self.host["templates"][template]["fractions"][i][j])
        pipe = None
        if model == "wide_resnet_500M_256":
            pipe = "augmix"
        elif model == "moe_690M_256":
            pipe = "tokens" if template == "low_sensitivity" else "online"
        options = {}
        candidates = self.plans.get((model, dk)) or [(scalar, None)]
        for estimate, plan in candidates:
            g = scalar*(estimate/candidates[0][0])
            cap, used = None, [0.]*hosts
            if pipe:
                counts, divisor = readers(route, plan, hosts, width)
                one, two = self.clock[pipe]
                bounds = []
                for i, count in enumerate(counts):
                    if count == 0:
                        continue
                    # Charge the physical CPU share. The data loader can consume
                    # beta/6 of this share, up to the active reader and lane counts.
                    b = min(quotas[i][1]*self.ratio, count, 1 if two is None else 2)
                    used[i] = b
                    service = one*b if b <= 1 else one*(2-b)+two*(b-1)
                    bounds.append(service*divisor/count)
                cap = min(bounds)
            v = g*fraction if cap is None else min(g*fraction, cap)
            options[plan] = (v, g, cap, tuple(used))
        return dk, scalar, exact, fraction, pipe, options

@lru_cache(maxsize=3)
def tables(base, frozen_sha, beta):
    require(digest(base/"freeze.json") == frozen_sha, "stale rates")
    return BudgetRates(base, beta)


def recount(path, meta, jobs, rates):
    route, arm = meta["route"], meta["arm"]
    stats, previous, altered, started = Counter(), {}, set(), set()
    with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
        for tick, line in enumerate(stream):
            row = json.loads(line)
            now, used, occupants = {}, Counter(), defaultdict(list)
            gains, loader, minimum, moved = Counter(), Counter(), Counter(), set()
            for e in row["running"]:
                for n, w, _, _ in e["nodes"]:
                    used[n] += w
                    occupants[n].append(e)
            eligible = {n for n, group in occupants.items() if arm != "S0" and len(group) > 1
                        and all(len(e["nodes"]) == 1 for e in group)}
            stats["commit_knapsacks"] += len(eligible)
            for e in row["running"]:
                j, gpu = e["job"], e["gpu"]
                model, tag = jobs[j]["model_key"], jobs[j]["template"]
                nodes = sorted(e["nodes"])
                quota = tuple((w, c, m) for n, w, c, m in nodes)
                dk, scalar, direct, f, pipe, opts = rates.scores(route, model, tag, gpu, quota)
                require((direct or meta["group"] == "B") and direct == (e["evidence"] == "exact"),
                        "unsupported scalar source")
                top, fastest = next(iter(opts)), best(opts)
                free = bool(e["changed"] or j not in previous or previous[j][0] != dk)
                optimize = free and arm == "Joint"
                plan = (fastest if optimize else top) if free else previous[j][1]
                require(j not in now and plan in opts, "invalid locked plan")
                now[j] = dk, plan
                v, g, cap, share = opts[plan]
                label = f"{path.name}/{tick}/{j}"
                require(e["ap"] == (list(plan) if plan else None)
                        and e["best_ap"] == (list(top) if top else None) and e["pipe"] == pipe
                        and all(close(e[k], x) for k, x in (
                            ("scalar", scalar), ("fraction", f), ("host_cap", cap),
                            ("gpu_samples_per_s", g), ("effective_samples_per_s", v),
                            ("gpu_first_effective", opts[top][0]))), label+" AP or speed")
                stats["job_rounds"] += 1
                stats["opaque_rounds"] += int(top is None)
                stats["multi_rounds"] += int(len(opts) > 1)
                stats["multi_decisions"] += int(free and len(opts) > 1)
                stats["locked_rounds"] += int(not free and len(opts) > 1)
                stats["decision_opportunities"] += int(free and fastest != top)
                stats["fallback_gpu_rounds"] += int(not direct)*sum(w for w, _, _ in quota)
                stats["input_binding_actual"] += int(v < g*f-1e-9)
                stats["opaque_binding"] += int(top is None and v < g*f-1e-9)
                if plan != top:
                    stats["nondefault_rounds"] += 1
                    if free:
                        stats["nondefault_decisions"] += 1
                        stats["alt_first_start"] += int(j not in started)
                        stats["alt_wrn"] += int(model == "wide_resnet_500M_256")
                        category = {(1, 2, 1): "to_dp2", (1, 1, 2): "to_mp2"}.get(plan, "to_mixed")
                        stats[category] += 1
                    altered.add(j)
                started.add(j)
                for i, (n, w, c, m) in enumerate(nodes):
                    equal = 6*CAP[gpu]*w/used[n]
                    require(close(m, 62.5*equal/6), label+" cache share")
                    loader[n] += share[i]
                    require(0 <= share[i] <= c*rates.ratio+1e-9 and loader[n] <= CAP[gpu]*rates.beta+1e-8,
                            label+" loader CPU overspend")
                    if not close(c, equal):
                        require(n in eligible and c/w in rates.host["cpu_per_gpu"], label+" CPU grid")
                        moved.add(n)
                        stats["active_contracts"] += 1
                    if n not in eligible:
                        continue
                    ref = rates.scores(route, model, tag, gpu, ((w, equal, m),))[-1]
                    outside = ref[best(ref) if optimize else plan][0]
                    require(v >= .8*outside - 1e-8, label+" service floor")
                    gains[n] += log(v/outside)
                    minimum[n] += rates.least_cpu(route, model, tag, gpu, w, m, optimize, plan, outside)
            for n in eligible:
                require(gains[n] >= -1e-8, "negative CPU objective")
                capacity = 6*CAP[occupants[n][0]["gpu"]]
                if minimum[n] > capacity + 1e-10:
                    require(n not in moved, "empty grid must keep exact equal shares")
                    stats["grid_empty_commits"] += 1
            previous = now
    stats["nondefault_jobs"] = len(altered)
    require(started == jobs.keys() and stats["nondefault_decisions"] ==
            sum(stats[k] for k in ("to_dp2", "to_mp2", "to_mixed")), "decision accounting")
    return stats


def audit(path: Path) -> dict:
    path = Path(path).resolve()
    base = path.parents[1]
    done = read_json(path/"complete.json")
    require(done["freeze_sha256"] == digest(base/"freeze.json") and
            {"run.json", "rounds.jsonl.gz", "jobs.json", "swap_events.json"} <= done["files"].keys()
            and all(digest(path/k) == v for k, v in done["files"].items()), "stale run")
    meta = read_json(path/"run.json")
    scene, group, seed, arm = (meta[k] for k in ("scene", "group", "seed", "arm"))
    frozen = read_json(base/"freeze.json")
    beta, pool = frozen["beta"], frozen["pool"]
    require(type(beta) in (int, float) and POOLS.get(beta) == pool == meta["pool"]
            and frozen["pools"][pool] == beta == meta["loader_per_gpu"]
            and close(meta["loader_ratio"], beta/6), "loader budget or pool name drift")
    require(path.name == f"{scene}_{group}_{seed}_{arm}" and frozen["scene"] == scene
            and frozen["stage"] == "task4_13" and frozen["route"] == "ends"
            and meta["stage"] == "task4_13" and [scene, group, seed, arm] in frozen["experiments"]
            and meta["route"] == "ends" and meta["read_mapping"] == ["ends", "pdt"]
            and meta["eligible_layouts"] == ("direct" if group == "D" else "native")
            and meta["ap_source"] == "estimate_ratios" and meta["panel"] == "datamix"
            and type(seed) is int and seed >= 53001 and group in ("B", "D")
            and arm in ("S0", "Joint", "Fixed") and meta["direct_only"] == (group == "D"),
            "bad matrix cell")
    require(meta["ap_selected"] == (arm == "Joint") and meta["ap_forecast"] == (arm != "S0")
            and meta["active_cpu"] == (arm != "S0") and not meta["active_cache"]
            and meta["queue_mode"] == ("fifo" if arm == "S0" else "short")
            and meta["mq_period"] == 12, "wrong policy")
    queries = meta["uncached_db_queries"]
    require(queries["direct"] > 0 and (group == "B" or not queries.get("fallback")), "indirect query")
    # Change only the old seed allowlist, scoped to the exact frozen cell.
    with SEED_LOCK, patch.object(legacy, "SEEDS", frozenset({seed})):
        checks = legacy.verify(path)
    jobs = {j["job"]: j for j in read_json(path/"jobs.json")}
    spec = frozen["inputs"][f"m30_l3_s{seed}"]
    require(len(jobs) == spec["jobs"] == 320
            and all(j["reference_source"] == "requested_official_exact" for j in jobs.values()),
            "initial reference coverage")
    require(Counter(str(j["requested_gpus"]) for j in jobs.values()) == spec["cards"]
            and Counter(j["model_key"]+"/"+j["reference_device_key"] for j in jobs.values()) == spec["requests"]
            and Counter(j["template"] for j in jobs.values()) == spec["templates"], "workload drift")
    assignment = frozen["composition"]
    by_width = Counter((j["model_key"], j["requested_gpus"]) for j in jobs.values())
    models = ("wide_resnet_500M_256", "moe_690M_256", "bert_760M_128")
    expected = Counter({(model, n): 2*qty for model, row in zip(models, assignment["matrix"], strict=True)
                        for n, qty in zip((1, 2, 4), row, strict=True)})
    require(by_width == expected and assignment["pool"] == pool and assignment["beta"] == beta,
            "model by requested card count differs from frozen design")
    stats = recount(path, meta, jobs, tables(base, done["freeze_sha256"], beta))
    require(stats["job_rounds"] == checks["slot_job_rounds"], "missing job rounds")
    for key in ("slot_gpu_rounds", "slot_reconfigs", "slot_reconfig_s", "rounds"):
        require(int(checks[key]) == checks[key], key)
        stats[key] = int(checks[key])
    recorded = meta["ap_stats"]
    require(stats["active_contracts"] == recorded.get("active_node_contracts", 0)
            and stats["commit_knapsacks"] == recorded.get("commit_knapsacks", 0)
            and stats["grid_empty_commits"] == recorded.get("grid_empty_commits", 0),
            "incorrect quota accounting")
    # Preview calls have no committed slot ledger. Cross-check their recorded bounds.
    calls = recorded.get("grid_empty_calls", 0)
    require(type(calls) is int and 0 <= calls-stats["grid_empty_commits"] <= recorded.get("forecast_knapsacks", 0)
            and (not calls or recorded["grid_min_excess_max"] > 0), "invalid empty-grid counters")
    stats["grid_empty_calls"] = calls
    swaps = read_json(path/"swap_events.json")
    require(len(swaps) == meta["swap_exceptions"] and all(x["unchanged"] and x["line"] == 835 for x in swaps),
            "unverified native exception")
    stats["native_guard_skips"] = len(swaps)
    return {k: stats[k] for k in COUNTS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for folder in parser.parse_args().paths:
        print(json.dumps(dict(run=folder.name, **audit(folder)), allow_nan=False))
