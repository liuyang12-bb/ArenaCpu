"""Replay one-step alternatives offline, with no calls back into the scheduler."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_profiles import CATALOG
from task3_0_slots import endpoint, changes

# Only the per-card host headroom and K change in these paired evaluations.
VARIANTS = ("gpu", "prop", "cap2", "share", "supply080", "supply125")
EPS = 1e-8
P = VARIANTS.index("share")


class MissingRate(Exception):
    """A returned trial layout has no valid speed in the native GPU oracle."""


def windows(i):
    yield "all"
    if i < 240:
        yield "0-239"
    elif i < 960:
        yield "240-959"
    else:
        yield "960-1439"
        yield "960-1199" if i < 1200 else "1200-1439"


def counts(rows):
    return {n: {j: k for j, k in Counter(slots).items() if j} for n, slots in rows.items()}


def invert(table):
    placements = defaultdict(dict)
    for n, jobs in table.items():
        for j, k in jobs.items():
            placements[j][n] = k
    return placements


def tuning_seconds(placement, previous):
    if previous is None:
        raise ValueError("Physical slot assignment is ambiguous")
    return min(40, 10 * len(placement)) if placement - previous else 0


def slots(job, placement, rows, base):
    return frozenset((n, i) for n in placement
                     for i, owner in enumerate(rows[n] if n in rows else base[n]) if owner == job)


class Rates:
    def __init__(self, run):
        self.jobs = {r["job"]: r for r in read_json(run / "jobs.json")}
        self.gpu = read_json(run / "gpu_rates.json")
        self.nodes = read_json(run / "nodes.json")
        self.cfg = read_json(run / "run.json")
        assert digest(CATALOG) == self.cfg["catalog_sha256"]
        self.catalog = read_json(CATALOG)
        self.n = self.cfg["rounds"]
        assert self.cfg["supply"] == 1.1 and self.cfg["input_map"] == "cards"
        assert self.cfg["policy"] == "share" and self.n <= 1440

    @lru_cache(maxsize=65536)
    def rates(self, j, gpu, hosts, width, factor):
        item = self.jobs[j]
        key = f"{hosts}_{gpu}_{hosts}_n_{width}_d"
        if key not in self.gpu[item["model_key"]]:
            raise MissingRate(j, item["model_key"], key)
        g, exact = self.gpu[item["model_key"]][key]
        strict = exact and item["reference_source"] == "requested_official_exact"
        k = item["k_samples_per_s"] * hosts * width / item["requested_gpus"]
        f = self.catalog["templates"][item["template"]]["fractions"]

        def limit(x):
            i = bisect_right(self.catalog["cpu_per_gpu"], self.cfg["cpu"] * x + 1e-9) - 1
            h = bisect_right(self.catalog["ram_gb_per_gpu"], self.cfg["ram"] * x + 1e-9) - 1
            if min(i, h) < 0:
                raise ValueError("Unsupported budget")
            return k * f[i][h]

        lim = limit(factor)
        values = (g, min(g, limit(1)), min(g, limit(min(factor, 2))), min(g, lim),
                  min(g, lim * .8 / 1.1), min(g, lim * 1.25 / 1.1))
        return values, strict, exact

    def evaluate(self, j, placement, used, previous, remaining, current_slots):
        if not placement:
            return (0.,) * 6, (0.,) * 6, True, True, None, 0., 0
        gpu = self.nodes[next(iter(placement))][0]
        width = next(iter(placement.values()))
        if any(v != width or self.nodes[n][0] != gpu for n, v in placement.items()):
            raise ValueError("Unexpected mixed hardware placement")
        factor = min(self.nodes[n][1] / used[n] for n in placement)
        if factor < 1:
            raise ValueError("Infeasible GPU occupancy")
        rates, strict, exact = self.rates(j, gpu, len(placement), width, factor)
        cost = tuning_seconds(current_slots, previous.get(j, frozenset()))
        rec = self.jobs[j]
        ref = rec["k_samples_per_s"] / 1.10
        work = remaining[j] * rec["batch"]
        progress = tuple(min(work, r * (300 - cost)) / ref for r in rates)
        return rates, progress, strict, exact, gpu, 1 - 1 / factor, cost


def trial_scores(rates, event, previous, remaining, excluded):
    """Evaluate all jobs touched by the original plan, including unchanged neighbours."""
    base = counts(event["base"])
    place = invert(base)
    used = {n: sum(values.values()) for n, values in base.items()}
    cache = {}
    for i, opt in enumerate(event["candidates"]):
        if not opt["feasible"]:
            continue
        rows = counts(opt["rows"])
        if any(len(slots) != rates.nodes[n][1] for n, slots in opt["rows"].items()):
            raise ValueError("Incomplete node replacement")
        job = opt["job"]
        affected = {job}
        for n in rows:
            affected.update(rows[n])
            affected.update(base.get(n, {}))
        changed = used.copy()
        changed.update({n: sum(values.values()) for n, values in rows.items()})
        deltas = [0.] * len(VARIANTS)
        other_loss = 0.
        strict = True
        missing = None
        for j in sorted(affected):
            if j not in cache:
                prior = place.get(j, {})
                try:
                    cache[j] = rates.evaluate(j, prior, used, previous, remaining,
                                              slots(j, prior, {}, event["base"]))
                except MissingRate as exc:
                    missing = ("before", *exc.args)
                    break
            old = cache[j]
            allocation = place.get(j, {}).copy()
            for n, row in rows.items():
                if j in row:
                    allocation[n] = row[j]
                else:
                    allocation.pop(n, None)
            if not allocation:
                raise ValueError(f"Unexpected eviction of {j} in {event['seq']}")
            try:
                new = rates.evaluate(j, allocation, changed, previous, remaining,
                                     slots(j, allocation, opt["rows"], event["base"]))
            except MissingRate as exc:
                missing = ("after", *exc.args)
                break
            strict &= new[2] and old[2]
            diff = [y - x for x, y in zip(old[1], new[1])]
            for t, v in enumerate(diff):
                deltas[t] += v
            if j != job:
                other_loss += max(0., -diff[P])
            else:
                target, source, benefit, cards = new, old, diff[P], sum(allocation.values())
        if missing:
            excluded.append([i, *missing])
            continue
        if opt["move"] != "fit":
            assert cards == opt["cards"] and target[4] == opt["to"]
        yield dict(i=i, job=job, move=opt["move"], direction=f"{source[4]}->{target[4]}",
                   strict=strict, direct_layouts=source[3] and target[3], pre=source[0],
                   post=target[0], idle=target[5], net=deltas, target_gain=benefit,
                   bystander_loss=other_loss, before_cost=source[6], after_cost=target[6],
                   affected=len(affected), selected=i == event["selected"])


def compare(scored, selected, allow_stay=True):
    """Common alternative set for winner, idle-only proxy and normalized comparisons."""
    zero = [0.] * len(VARIANTS)
    chosen = next((x for x in scored if x["i"] == selected), None)
    assert (chosen is None) == (selected is None)
    arena = chosen["net"] if chosen else zero
    options = list(scored)
    stay = dict(net=zero, i=None, job=None, strict=True, move="stay")
    if allow_stay:
        options.append(stay)
    first = chosen or stay
    def best(key):
        # Keep the actual choice on ties.
        return max([first] + options, key=key)
    winners = [best(lambda x: x["net"][t]) for t in range(len(VARIANTS))]
    idle = max(scored, key=lambda x: (x["idle"], x["selected"])) if scored else stay
    return first, arena, winners, idle


class Totals:
    def __init__(self):
        self.counter = Counter()
        self.direction = defaultdict(Counter)
        self.by_variant = defaultdict(Counter)
        self.jobs = defaultdict(set)
        self.slots = defaultdict(set)
        self.hist = defaultdict(Counter)
        self.examples = {}
        self.time = Counter()
        self.cards = 0

    def tag(self, label, step, entry):
        j = entry["job"]
        if j is not None:
            self.jobs[label].add(j)
            self.slots[label].add((step["round"], j))
        self.counter[label] += 1

    def record(self, step, scores, comparison):
        c = self.counter
        kind = step["kind"]
        c[kind + "_steps"] += 1
        self.hist[kind][str(sum(bool(x["feasible"]) for x in step["candidates"]))] += 1
        c[kind + "_selected"] += step["selected"] is not None
        if kind == "restart":
            return
        c[kind + "_unrated_candidates"] += len(step.get("excluded", []))
        if comparison is None:
            c[kind + "_unrated_anchor"] += 1
            return
        first, arena, winners, idle = comparison
        if kind == "arrival":
            c["arrival_multiple"] += len(scores) > 1
            c["arrival_better_option"] += winners[P]["net"][P] > arena[P] + EPS
            c["arrival_strict_better_option"] += first["strict"] and any(
                x["strict"] and x["net"][P] > arena[P] + EPS for x in scores)
            return

        c["attempted"] += len(step["candidates"])
        c["searched_jobs"] += len(step["searched"])
        c["feasible"] += len(scores)
        c["steps_with_options"] += bool(scores)
        c["steps_with_multiple"] += len(scores) > 1
        c["steps_with_best_gpu_choice_helping"] += arena[P] > EPS
        c["chosen_negative"] += arena[P] < -EPS
        c["idle_beats_arena"] += idle["net"][P] > arena[P] + EPS
        c["gpu_normalized_beats_arena"] += winners[0]["net"][P] > arena[P] + EPS
        c["idle_worse_than_arena"] += idle["net"][P] < arena[P] - EPS
        for t, name in enumerate(VARIANTS):
            d = self.by_variant[name]
            winner = winners[t]
            d["better_than_arena"] += winner["net"][t] > arena[t] + EPS
            d["better_than_arena_and_stay"] += winner["net"][t] > max(arena[t], 0.) + EPS
            d["strict_better_than_arena_and_stay"] += first["strict"] and any(
                x["strict"] and x["net"][t] > max(arena[t], 0.) + EPS for x in scores)
            d["htc_reversals"] += sum(
                x["move"] == "htc" and x["pre"][0] > x["post"][0] + EPS and
                x["post"][t] > x["pre"][t] + EPS for x in scores)
        reversals, strict_reversals, ties, net_reversals = [], [], [], []
        for x in scores:
            self.tag(x["move"] + "_feasible", step, x)
            c[x["move"] + "_chosen"] += x["selected"]
            c["strict_options"] += x["strict"]
            if x["move"] != "htc":
                continue
            d = self.direction[x["direction"]]
            d["trials"] += 1
            d["direct"] += x["direct_layouts"]
            d["strict"] += x["strict"]
            g = x["post"][0] - x["pre"][0]
            v = x["post"][P] - x["pre"][P]
            if g > EPS and v < -EPS:
                self.tag("faster_gpu_but_slower", step, x)
            if g < -EPS and abs(v) <= EPS:
                self.tag("slower_gpu_tied", step, x)
                d["tied"] += 1
                ties.append(x)
                if x["net"][P] >= -EPS and x["bystander_loss"] <= EPS:
                    self.tag("cost_neutral_tie", step, x)
            if g < -EPS and v > EPS:
                reversals.append(x)
                self.tag("reversals", step, x)
                d["reversals"] += 1
                if x["direct_layouts"]:
                    self.tag("direct_reversals", step, x)
                if x["strict"]:
                    strict_reversals.append(x)
                    self.tag("strict_reversals", step, x)
                if x["net"][P] > EPS and x["target_gain"] > EPS:
                    self.tag("positive_reversals", step, x)
                    d["positive"] += 1
                    if x["bystander_loss"] <= EPS:
                        self.tag("no_harm_reversals", step, x)
                    if x["net"][P] > arena[P] + EPS:
                        net_reversals.append(x)
        c["steps_with_reversal"] += bool(reversals)
        c["steps_with_strict_reversal"] += bool(strict_reversals)
        c["steps_with_tie"] += bool(ties)
        c["steps_with_reversal_beating_both"] += bool(net_reversals)
        c["steps_with_strict_reversal_beating_both"] += first["strict"] and any(
            x["strict"] for x in net_reversals)
        # Fix Arena's selected target job to distinguish config choice from
        # changing which running job would be upgraded in this step.
        if first["i"] is not None:
            same = [x for x in scores if x["job"] == first["job"]]
            c["selected_with_multiple_for_same_job"] += len(same) > 1
            same_best = max(same, key=lambda x: x["net"][P])
            if same_best["net"][P] > max(0., arena[P]) + EPS:
                self.tag("same_job_gain", step, same_best)
            better = [x for x in same if x["strict"] and first["strict"] and
                      x["net"][P] > max(0., arena[P]) + EPS]
            if better:
                win = max(better, key=lambda x: x["net"][P])
                self.tag("same_job_strict_gain", step, win)
                c["same_job_strict_no_harm"] += win["bystander_loss"] <= EPS
                c["same_job_strict_same_card"] += any(
                    first["move"] == x["move"] == "htc" for x in better)
                if "same_job" not in self.examples:
                    self.examples["same_job"] = [step["round"], step["seq"], first["i"], win["i"]]
            c["selected_below_stay_strict"] += first["strict"] and arena[P] < -EPS
            c["selected_gpu_gain_host_flat_or_worse"] += (
                first["post"][0] > first["pre"][0] + EPS and
                first["post"][P] <= first["pre"][P] + EPS)
            c["selected_gpu_gain_host_flat_or_worse_strict"] += (
                first["strict"] and first["post"][0] > first["pre"][0] + EPS and
                first["post"][P] <= first["pre"][P] + EPS)
        winner = winners[P]
        if winner["net"][P] > max(0., arena[P]) + EPS:
            self.tag("positive_alternative", step, winner)
            c["positive_" + winner["move"]] += 1
            c["positive_alternative_no_bystander_loss"] += winner["bystander_loss"] <= EPS
            c["beats_idle_and_arena"] += winner["net"][P] > idle["net"][P] + EPS
            c["beats_gpu_normalized_and_arena"] += winner["net"][P] > winners[0]["net"][P] + EPS
            aligned = [x for x in scores if x["strict"] and first["strict"] and
                       x["net"][P] > max(0., arena[P]) + EPS]
            if aligned:
                self.tag("positive_strict", step, max(aligned, key=lambda v: v["net"][P]))
            # Isolate decisions for which the same scoring without host limits
            # would fail to recover the improvement.
            strict_opts = [x for x in scores if x["strict"]]
            if aligned:
                _, _, strict_winners, strict_idle = compare(strict_opts, step["selected"])
            stronger = [x for x in aligned if x["net"][P] > max(
                strict_idle["net"][P], strict_winners[0]["net"][P]) + EPS]
            if stronger:
                self.tag("positive_strict_beyond_controls", step,
                         max(stronger, key=lambda v: v["net"][P]))
            if "positive" not in self.examples:
                self.examples["positive"] = [step["round"], step["seq"], first["i"], winner["i"]]
        if reversals and "reversal" not in self.examples:
            self.examples["reversal"] = [step["round"], step["seq"], reversals[0]["i"]]

    def result(self):
        return dict(counts=dict(self.counter), variants={k: dict(v) for k,v in self.by_variant.items()},
                    feasible_option_histograms={k: dict(v) for k, v in self.hist.items()},
                    htc_directions={k: dict(v) for k, v in self.direction.items()},
                    coverage={k: dict(distinct_jobs=len(ids), distinct_job_rounds=len(self.slots[k]),
                                      gpu_rounds=self.time[k], gpu_rounds_in_window=self.cards,
                                      gpu_time_pct=100*self.time[k]/self.cards if self.cards else 0)
                              for k, ids in self.jobs.items()}, examples=self.examples)


def analyze(run, out):
    rates = Rates(run)
    summaries = defaultdict(Totals)
    out.mkdir(parents=True, exist_ok=True)
    rows = 0
    verification = Counter()
    with gzip.open(run / "rounds.jsonl.gz", "rt") as timeline, \
            gzip.open(run / "decisions.jsonl.gz", "rt") as decisions, \
            gzip.open(out / "scores.jsonl.gz", "wt", compresslevel=2) as output:
        stream = map(json.loads, decisions)
        step = next(stream, None)
        previous = {}
        for i, line in enumerate(timeline):
            row = json.loads(line)
            assert row["round"] == i
            current = {j["job"]: {n: k for n, k, _, _ in j["nodes"]} for j in row["running"]}
            group_steps = []
            while step is not None and step["round"] == i:
                group_steps.append(step)
                step = next(stream, None)
            final_slots = endpoint(group_steps, row, previous)
            flags = changes(final_slots, previous)
            remaining = {j["job"]: j["remaining_iterations"] for j in row["running"]}
            used = Counter()
            for p in current.values():
                used.update(p)
            for x in row["running"]:
                j = x["job"]
                if flags[j] != x["changed"]:
                    raise ValueError(f"Physical slot mismatch at {i} for {j}")
                verification["verified_running_job_rounds"] += 1
                verification["verified_reschedules"] += flags[j]
                predicted = rates.evaluate(j, current[j], used, previous, remaining, final_slots[j])[0]
                if abs(predicted[P] - x["effective_samples_per_s"]) > 1e-7 or abs(
                        predicted[0] - x["gpu_samples_per_s"]) > 1e-7:
                    raise ValueError(f"Rate mismatch at {i} for {j}")
            groups = [summaries[w] for w in windows(i)]
            for decision in group_steps:
                rows += 1
                assert decision["seq"] == rows
                scored, comparison = [], None
                if decision["kind"] != "restart":
                    excluded = decision["excluded"] = []
                    scored = list(trial_scores(rates, decision, previous, remaining, excluded))
                    best, idle_idx = None, None
                    if not any(x[0] == decision["selected"] for x in excluded):
                        comparison = compare(scored, decision["selected"], decision["kind"] == "upgrade")
                        first, arena, winners, idle = comparison
                        best, idle_idx = [x["i"] for x in winners], idle["i"]
                    result = dict(seq=decision["seq"], round=i, kind=decision["kind"], arena=decision["selected"],
                                  last=decision is group_steps[-1], pending=len(row["pending"]),
                                  idle=idle_idx, best=best, feasible=scored, excluded=excluded)
                    output.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
                for group in groups:
                    group.record(decision, scored, comparison)
                if decision["kind"] == "upgrade" and decision is group_steps[-1]:
                    for w in windows(i):
                        summaries[w + "_last"].record(decision, scored, comparison)
            groups += [summaries[w + "_last"] for w in windows(i)]
            for group in groups:
                group.cards += sum(used.values())
                for j, p in current.items():
                    for tag, slots_seen in group.slots.items():
                        if (i, j) in slots_seen:
                            group.time[tag] += sum(p.values())
            previous = final_slots
        assert i + 1 == rates.n and step is None
    write_json(out / "candidates.json", dict(run=run.name, decisions=rows, variants=VARIANTS,
        inputs={name: digest(run / name) for name in ("run.json", "jobs.json", "nodes.json",
            "gpu_rates.json", "rounds.jsonl.gz", "decisions.jsonl.gz")},
        verification=dict(verification), analyzer=digest(Path(__file__)),
        slots_sha256=digest(Path(__file__).with_name("task3_0_slots.py")),
        windows={k: v.result() for k, v in summaries.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run, args.out)
