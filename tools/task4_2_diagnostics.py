"""Post-hoc mechanisms of the audited Task 4.2 policies. No new simulations.

Read paired jobs, audited counters and physical slot decisions. Predictions are
per decision. Multiple forecasts can overlap, so they do not measure JCT.
"""
import argparse
from collections import Counter, defaultdict
import csv
from math import fsum, isclose, isfinite
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_audit import require
from task3_3_audit import ORACLE
from task3_3_load import write_csv
from task3_8_audit import same_inputs
import task4_1_diagnostics as prior
import task4_2_matrix as m


CONTROLS = ("share", "compact", "transfer")
KINDS = ("grow", "htc", "swap")
ALLOWED = dict(transfer=("grow", "htc"), cross=("htc",), swap=("swap",), balance=KINDS, burst=KINDS)
ACTIONS = (*prior.ACTIONS, "burst_proposals", "burst_accepted", "burst_smaller", "pair_time_rejected", "pair_swap",
           "pair_commit_searches")
SAVINGS = ("saved_s", "donor_saved_s", "receiver_saved_s")


def decision(move, final, policy, cutoff):
    """Final type and grant can differ after subsequent ordinary upgrades."""
    kind, gpu, src = move["kind"], move["gpu"], move["source_gpu"]
    donor, receiver, n = move["donor"], move["receiver"], move["cards"]
    require(kind in ALLOWED.get(policy, ()) and (src == gpu) == (kind == "grow")
            and donor != receiver and donor in final and receiver in final and n in (1, 2, 4, 8)
            and 0 <= move["idle"] < n and isfinite(move["gain"]) and move["gain"] > 0, "Invalid pair")
    before, after = move["budget_before"], move["budget_after"]
    mid = before if policy == "transfer" else move["budget_mid"]
    require(0 <= after <= mid <= before and (kind == "swap" or mid == before), "Changed pair budget")
    if policy in m.ARMS:
        require(all(isfinite(move[k]) for k in SAVINGS)
                and (policy not in ("balance", "burst") or move["saved_s"] > 0), "Invalid time forecast")
    donor_kept = final[donor] == (src if kind == "swap" else gpu, n)
    receiver_kept = final[receiver] == (gpu, 2*n if kind == "grow" else n)
    return dict(move, budget_mid=mid, phase="submission" if move["round"] < cutoff else "drain",
                donor_kept=donor_kept, receiver_kept=receiver_kept, both_kept=donor_kept and receiver_kept)


def pair_counts(events, policy):
    result = prior.pair_counts(events)
    swapped = sum(e["cards"] for e in events if e["kind"] == "swap")
    # Swaps move both jobs to a new GPU type and shrink neither job.
    result["swap_cards_per_side"] = swapped
    result["donor_cards_released"] -= swapped
    result["rhd_before_mid"] = sum(e["budget_before"]-e["budget_mid"] for e in events)
    result["rhd_after_mid"] = result["rhd_debit"]-result["rhd_before_mid"]
    for k in SAVINGS:
        result[k] = fsum(e[k] for e in events) if policy in m.ARMS else None
    result["other_saved_s"] = (fsum(e["saved_s"]-e["donor_saved_s"]-e["receiver_saved_s"] for e in events)
                               if policy in m.ARMS else None)
    result["positive_forecasts"] = sum(e["saved_s"] > 0 for e in events) if policy in m.ARMS else None
    return result


def move_rows(events, policy, mix):
    for phase in prior.PHASES:
        for kind in ("all", *KINDS):
            group = [e for e in events if e["phase"] == phase and (kind == "all" or e["kind"] == kind)]
            yield dict(mix=mix, policy=policy, phase=phase, kind=kind, **pair_counts(group, policy))


def move_log(path, manifest, nodes, audit):
    policy = manifest["policy"]
    require(digest(path/"bridge.json") == manifest["bridge_sha256"] and
            digest(path/"slots.jsonl.gz") == manifest["slots_sha256"], "Changed decision history")
    bridge = read_json(path/"bridge.json")
    require(bridge["arm"] == policy, "Wrong policy")
    grouped = defaultdict(list)
    for move in bridge["moves"]:
        grouped[move["round"]].append(move)
    events = []
    if grouped:
        for row in prior.records(path/"slots.jsonl.gz"):
            moves = grouped.pop(row["round"], [])
            if moves:
                final = prior.after_owners(row["after"], nodes)
                for move in moves:
                    item = decision(move, final, policy, manifest["rounds"])
                    events.append(dict(item, seed=manifest["seed"]))
    require(not grouped, "Pair outside a recorded decision")
    counts = pair_counts(events, policy)
    checks = dict(pair_commits=counts["moves"], pair_cards=sum(e["cards"] for e in events),
                  **{"pair_"+kind: sum(e["kind"] == kind for e in events) for kind in KINDS})
    require(all(bridge["events"].get(k, 0) == v for k, v in checks.items()), "Inconsistent bridge counts")
    checks.update(pair_rounds=counts["move_rounds"], pair_budget_spent=counts["rhd_debit"],
                  pair_commit_searches=counts["moves"]+checks["pair_swap"])
    require(all(int(audit[k]) == v for k, v in checks.items()), "Inconsistent audit counts")
    if policy in m.ARMS:
        require(isclose(float(audit["pair_saved_s"]), counts["saved_s"], abs_tol=1e-8),
                "Inconsistent forecast total")
    return events


def actions(rows, mix, policy):
    sums = {k: sum(int(r.get(k) or 0) for r in rows) for k in ACTIONS}
    schedule = fsum(float(r["scheduler_s"]) for r in rows)
    quota = fsum(float(r.get("host_allocation_wall_s") or 0) for r in rows)
    return dict(mix=mix, policy=policy, **sums, scheduler_s=schedule, host_allocation_wall_s=quota,
                pair_saved_s=fsum(float(r["pair_saved_s"]) for r in rows) if policy in m.ARMS else None,
                mean_scheduler_and_quota_ms=1000*(schedule+quota)/sums["rounds"],
                fallback_pct=100*sums["fallback_gpu_rounds"]/sums["slot_gpu_rounds"])


def integer(value):
    nearest = round(value)
    require(nearest >= 0 and isclose(value, nearest, abs_tol=1e-6, rel_tol=0), "Fractional exposure")
    return nearest


def exposure(run, jobs, cutoff, audit):
    """Recover integer counts from the pinned runs table and check against jobs and slots."""
    require(int(run["submission_rounds"]) == cutoff, "Changed cutoff")
    first = sum(min(j["jct_s"], (cutoff-j["arrive_round"])*300) for j in jobs.values())
    total = sum(j["jct_s"] for j in jobs.values())
    result = {}
    for phase, seconds in zip(prior.PHASES, (first, total-first), strict=True):
        periods = int(run[phase+"_rounds"])
        c = Counter({k: integer(periods*float(run[phase+"_mean_"+k] or 0)) for k in ("running", "waiting")})
        c["gpu_rounds"] = integer(12*float(run[phase+"_gpu_hours"]))
        require(300*(c["running"]+c["waiting"]) == seconds, "Phase time mismatch")
        result[phase] = c
    merged = sum(result.values(), Counter())
    require(merged["running"] == int(audit["slot_job_rounds"])
            and merged["gpu_rounds"] == int(audit["slot_gpu_rounds"])
            and 300*merged["waiting"] == sum(j["queue_s"] for j in jobs.values()), "Exposure mismatch")
    return result


def decompose(plan, mix, jobs, hist, winner, rates, catalog, tables):
    seeds = plan["seeds"]
    n = len(seeds)*plan["jobs"]
    quartiles = defaultdict(list)
    for seed in seeds:
        base = jobs[seed, "share"]
        order = sorted(base, key=lambda uid: (prior.size(base[uid], rates, catalog), uid))
        require(len(order) == plan["jobs"] and len(order)%4 == 0, "Unbalanced size quartiles")
        for i, uid in enumerate(order):
            quartiles[1+4*i//len(order)].append((seed, uid))

    def total(policy):
        return sum(j["jct_s"] for s in seeds for j in jobs[s, policy].values())

    for ref in CONTROLS:
        denominator = total(ref)
        steps = list(prior.phase_pairs(hist, mix, winner, ref, n, denominator))
        tables["phase_pairs"].extend(steps)
        pp = 0.
        for q, members in quartiles.items():
            def avg(policy, key):
                return sum(jobs[s, policy][j][key] for s, j in members)/len(members)
            a, b = avg(winner, "jct_s"), avg(ref, "jct_s")
            wait = avg(ref, "queue_s")-avg(winner, "queue_s")
            contribution = 100*(b-a)*len(members)/denominator
            pp += contribution
            tables["sizes"].append(dict(mix=mix, policy=winner, control=ref, quartile=q, jobs=len(members),
                                        mean_jct_s=a, control_mean_jct_s=b, gain_pct=100*(1-a/b),
                                        queue_saved_s=wait, run_saved_s=b-a-wait, contribution_pp=contribution))
        require(isclose(pp, 100*(1-total(winner)/denominator), abs_tol=1e-8)
                and isclose(pp, sum(r["contribution_pp"] for r in steps), abs_tol=1e-8),
                "Quartile or phase accounting mismatch")


def indexed(path):
    with path.open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    result = {r["run"]: r for r in rows}
    require(len(result) == len(rows), "Duplicate run")
    return result


def groups(base, plan, audit, details, runs, mix, tables):
    jobs, cutoffs, hist = {}, {}, defaultdict(Counter)
    for p in plan["policies"]:
        events, counters = [], []
        for seed in plan["seeds"]:
            cell = m.Cell(mix, 3, 6, seed, p)
            path = m.folder(base, cell)
            pins = audit["files"][path.name]
            for name in ("jobs.json", "run.json"):
                require(digest(path/name) == pins[name], "Changed "+str(path/name))
            manifest = read_json(path/"run.json")
            run, counts = runs[path.name], details[path.name]
            require(all(manifest[k] == v and run[k] == counts[k] == str(v) for k, v in cell._asdict().items()),
                    "Wrong replay")
            cutoff = manifest["rounds"]
            sample = read_json(path/"jobs.json")
            if p == "share":
                jobs[seed, p] = {r["job"]: r for r in sample}
                cutoffs[seed] = cutoff
            else:
                jobs[seed, p] = same_inputs(sample, jobs[seed, "share"])
            require(len(sample) == len(jobs[seed, p]) == plan["jobs"] and cutoffs[seed] == cutoff,
                    "Unpaired jobs or cutoff")
            for phase, c in exposure(run, jobs[seed, p], cutoff, counts).items():
                hist[p, phase, "all"].update(c)
            counters.append(counts)
            if p in ALLOWED:
                spec = m.source(base, cell)/m.hold.SPEC
                require(digest(spec) == manifest["topology_sha256"], "Changed topology")
                events.extend(move_log(path, manifest, topology(spec), counts))
        tables["actions"].append(actions(counters, mix, p))
        if p in ALLOWED:
            tables["moves"].extend(move_rows(events, p, mix))
    return jobs, hist


def diagnose(base):
    plan, report, audit = (read_json(base/name) for name in ("freeze.json", "analysis.json", "audit.json"))
    require(report["audit_sha256"] == digest(base/"audit.json") and audit["csv_sha256"] == digest(base/"audit.csv")
            and report["freeze_sha256"] == audit["freeze_sha256"] == digest(base/"freeze.json")
            and report["output_sha256"]["runs.csv"] == digest(base/"runs.csv")
            and plan["stage"] == report["stage"] and audit["complete_matrix"]
            and not audit["budget_violations"] and not audit["rate_mismatches"], "Changed or incomplete analysis")
    require(digest(CATALOG) == plan["oracle"]["catalog_sha256"] and
            digest(ORACLE/"gpu_rates.json") == plan["oracle"]["gpu_rates_sha256"], "Profile drift")
    details, runs = indexed(base/"audit.csv"), indexed(base/"runs.csv")
    require(len(details) == plan["cells"] == len(m.cells(plan))
            and details.keys() == runs.keys() == audit["files"].keys()
            and plan["policies"] == [*CONTROLS, *m.ARMS], "Wrong run coverage")
    pick = m.selection(base) if plan["stage"] == "dev" else plan["selection"]
    winner = pick["winner"]
    require(winner in m.ARMS, "Invalid selected policy")
    rates, catalog = read_json(ORACLE/"gpu_rates.json"), read_json(CATALOG)
    tables = defaultdict(list)
    for mix in plan["mixes"]:
        jobs, hist = groups(base, plan, audit, details, runs, mix, tables)
        decompose(plan, mix, jobs, hist, winner, rates, catalog, tables)
    files = {}
    for name, rows in tables.items():
        path = base/(name+".csv")
        write_csv(path, rows)
        files[path.name] = digest(path)
    info = dict(stage=plan["stage"], winner=winner, post_hoc=True, output_sha256=files,
                analysis_sha256=digest(base/"analysis.json"), source_sha256=digest(Path(__file__)),
                inherited_sha256={name: digest(Path(__file__).with_name(name+".py"))
                                  for name in ("task4_0_diagnostics", "task4_1_diagnostics", "task4_2_matrix")},
                actions="Policy totals. Scheduler plus host allocation time is normalized per replay round.",
                sizes="Within-window quartiles of predicted initial single-card time. Positive means saved.",
                phase_pairs="Winner versus three controls. Phase savings divide by all submitted jobs and "
                            "contribution points divide by control total JCT, including drain.",
                moves="Each committed decision compared with final physical type and width in the same round. "
                      "Ordinary upgrades can alter either final allocation. Donor cards released count "
                      "only shrinks. Swaps report cards per side and can debit both migration legs. "
                      "Blank retention rates mean no moves. "
                      "Forecasts sum over overlapping decisions including other jobs. They are unavailable "
                      "on Transfer and cannot be interpreted as realized JCT savings.")
    write_json(base/"diagnostics.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=m.BASE)
    diagnose(parser.parse_args().base.resolve())
