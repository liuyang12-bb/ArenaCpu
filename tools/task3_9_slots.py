"""Check physical slot traces against the independent closed-loop service ledger.

The input is a completed instrumented Arena replay (Share, native, or target).
Only peak_* fields are maxima. All slot_* values are additive across replays.
RHD statistics include discarded candidate searches. Their recording hook
checks individual searches, whereas these files retain only phase totals/peaks.
"""
from collections import Counter, defaultdict
import gzip
import json
from math import isclose, isfinite
from pathlib import Path


PERIOD = 300
LIMITS = dict(global_eta=4096, local_eta=256, upgrades=10, restarts=100, tune=[10, 20, 40, 40, 40])
FIT = "_fit_new_jobs"
RESTART = "_pending_jobs_restart_trial"
INTRO = "_introspective_migration_search"
UPGRADE = "_running_jobs_upgrade_trial"
SWAP = "_eliminate_unnecessary_suspend_resume"
COUNTS = {"resets", "commits", "searches", "iterations", "peak_iterations", "peak_pass_debit"}


def check(test, message):
    if not test:
        raise ValueError(message)


def unique(items):
    record = dict(items)
    check(len(record) == len(items), "Duplicate JSON key")
    return record


def phases(decision, arrivals, ended, prior_wait, running, pending, partial, stats, context):
    expected = []
    waiting_after_restart = pending - arrivals
    if not ended:
        check(prior_wait == waiting_after_restart, context + "queue turnover without a release")
    if ended:
        expected.extend([INTRO, RESTART])
        if not arrivals:
            expected.append(UPGRADE)
        expected.append(SWAP)
    if arrivals:
        expected.extend([FIT, UPGRADE, SWAP])
    check([p["name"] for p in decision["phases"]] == expected, context + "phase sequence")
    check(decision["limits"] == LIMITS, context + "changed native limits")
    for p in decision["phases"]:
        name, c = p["name"], Counter(p["counts"])
        label = context + name
        check(c.keys() <= COUNTS and all(type(n) is int and n >= 0 for n in c.values()),
              label + " invalid counters")
        resets, commits, searches = c["resets"], c["commits"], c["searches"]
        peak, debit, loops = c["peak_iterations"], c["peak_pass_debit"], c["iterations"]
        # A failed search can return the original balance even after 256 loops.
        check(peak <= LIMITS["local_eta"] and peak <= loops <= peak * searches
              and debit <= min(loops, LIMITS["global_eta"]), label + " RHD limits")
        check(not searches or resets > 0, label + " missing search budget")
        if name == SWAP:
            check(not searches and not resets and commits <= 1, label + " writeback count")
            stats["slot_swap_skips"] += 1 - commits
        else:
            check(commits <= searches, label + " actions without searches")
        if name == FIT:
            check(resets == 1 and searches >= len(arrivals) and commits == len(arrivals & running),
                  label + " new admissions")
        if name == INTRO:
            check(resets == bool(partial) and commits <= len(partial), label + " cross-node search")
        if name == RESTART:
            # Opportunistic jobs suspended in this very pass may restart before
            # the final snapshot. They count as commits but incur no waiting.
            from_queue = len(prior_wait & running)
            # A nonempty queue left behind adds one failed scan unless capped.
            check(bool(resets) == bool(prior_wait) and from_queue <= commits <= resets
                  and resets == min(commits + bool(waiting_after_restart), LIMITS["restarts"])
                  and (bool(from_queue) if commits else prior_wait == waiting_after_restart)
                  and commits <= len(running - arrivals), label + " restart budget")
            stats["slot_restart_commits"] += commits
            stats["slot_same_round_restarts"] += commits - from_queue
            stats["peak_restart_trials"] = max(stats["peak_restart_trials"], resets)
        if name == UPGRADE:
            check(resets == bool(running) and commits <= LIMITS["upgrades"], label + " upgrade budget")
            stats["slot_upgrade_commits"] += commits
            stats["peak_upgrades"] = max(stats["peak_upgrades"], commits)
        stats["slot_budget_resets"] += resets
        stats["slot_searches"] += searches
        stats["slot_rhd_iterations"] += loops
        stats["peak_iterations"] = max(stats["peak_iterations"], peak)
        stats["peak_pass_debit"] = max(stats["peak_pass_debit"], debit)


def occupancy(table, nodes, context):
    check(table.keys() == nodes.keys(), context + "missing or extra hardware")
    layout = defaultdict(Counter)
    for n, (_, width) in nodes.items():
        slots = table[n]
        check(isinstance(slots, list) and len(slots) == width, context + n + " wrong width")
        for job in slots:
            check(isinstance(job, str), context + n + " invalid owner")
            if job:
                layout[job][n] += 1
    return layout


def verify_slots(path: Path, nodes):
    """Validate without importing Arena, the recorder, executor or other auditors."""
    path = Path(path)
    manifest = json.loads((path / "run.json").read_text(encoding="utf8"), object_pairs_hook=unique)
    records = json.loads((path / "jobs.json").read_text(encoding="utf8"), object_pairs_hook=unique)
    jobs = {j["job"]: j for j in records}
    check(nodes and jobs and len(jobs) == len(records), "Empty topology or invalid jobs")
    check(manifest["fast_quiet"] is True and manifest["overhead"] == "arena", "Unsupported timing mode")
    arrivals = defaultdict(set)
    for j, job in jobs.items():
        check(j and type(job["arrive_round"]) is int and 0 <= job["arrive_round"] < manifest["rounds"]
              and job["input_iter"] > 0 and job["batch"] > 0, "Invalid job input")
        arrivals[job["arrive_round"]].add(j)
    remaining = {j: float(job["input_iter"]) for j, job in jobs.items()}
    active, waiting, ended = set(), set(), set()
    changes, waits, starts = Counter(), Counter(), {}
    table = {n: [""] * w for n, (_, w) in nodes.items()}
    old = {}
    stats = Counter(slot_same_layout_charges=0, slot_uncharged_shrinks=0, slot_resumes=0,
                    slot_same_layout_charge_s=0, slot_uncharged_shrink_waiver_s=0,
                    slot_charge_s=0, slot_startup_s=0, slot_final_round_charges=0,
                    slot_decisions=0, slot_quiet_rounds=0, slot_job_rounds=0, slot_gpu_rounds=0)
    with gzip.open(path / "slots.jsonl.gz", "rb") as trace, gzip.open(path / "rounds.jsonl.gz", "rb") as rows:
        for i, line in enumerate(rows):
            row = json.loads(line, object_pairs_hook=unique)
            context = f"{path.name} round {i}: "
            if i == 0:
                origin = row["interval_start_s"]
            now = origin + i * PERIOD
            check(type(row["round"]) is int and row["round"] == i and row["interval_start_s"] == now,
                  context + "clock drift")
            active.update(arrivals[i])
            running = {e["job"]: e for e in row["running"]}
            current = set(running)
            pending = set(row["pending"])
            check(len(running) == len(row["running"]) and len(pending) == len(row["pending"])
                  and current.isdisjoint(pending) and current | pending == active, context + "active set")
            charged = set()
            if arrivals[i] or ended:
                raw = trace.readline()
                check(raw, context + "missing slot decision")
                d = json.loads(raw, object_pairs_hook=unique)
                check(type(d["round"]) is int and d["round"] == i and d["before"] == table,
                      context + "slot continuity")
                partial = {j for j, loc in old.items() if j not in ended and len(loc) > 1
                           and any(k < nodes[n][1] for n, k in loc.items())}
                phases(d, arrivals[i], ended, waiting, current, pending, partial, stats, context)
                layout = occupancy(d["after"], nodes, context)
                charged = {j for n in nodes for k, j in enumerate(d["after"][n])
                           if j and j != table[n][k]}
                check(sorted(charged) == d["changed"], context + "slot delta")
                table = d["after"]
                stats["slot_decisions"] += 1
            else:
                layout = old
                stats["slot_quiet_rounds"] += 1
            check(layout.keys() == current, context + "physical and running owners differ")
            waits.update(pending)
            ended = set()
            for j, entry in running.items():
                label = context + j
                loc = layout[j]
                n = sum(loc.values())
                check(n in (1, 2, 4, 8, 16) and len(set(loc.values())) == 1
                      and len(entry["nodes"]) == len(loc)
                      and {a for a, *_ in entry["nodes"]} == loc.keys()
                      and all(nodes[a][0] == entry["gpu"] and type(k) is int and loc[a] == k
                              for a, k, _, _ in entry["nodes"]), label + " physical placement")
                check(entry["changed"] is (j in charged), label + " executor charge flag")
                fee = min(10*n, 40) if j in charged else 0
                if fee:
                    changes[j] += 1
                    stats["slot_charge_s"] += fee
                    if j not in starts:
                        starts[j] = now
                        stats["slot_startup_s"] += fee
                    elif j not in old:
                        stats["slot_resumes"] += 1
                    elif loc == old[j]:
                        stats["slot_same_layout_charges"] += 1
                        stats["slot_same_layout_charge_s"] += fee
                elif loc != old[j]:
                    check(n < sum(old[j].values()), label + " uncharged new slots")
                    stats["slot_uncharged_shrinks"] += 1
                    # Same fixed trajectory under the 3.8 layout-only criterion.
                    # A waived charge is never deducted from actual progress.
                    stats["slot_uncharged_shrink_waiver_s"] += min(10*n, 40)
                stats["slot_job_rounds"] += 1
                stats["slot_gpu_rounds"] += n
                rate = entry["effective_samples_per_s"] / jobs[j]["batch"]
                check(isfinite(rate) and rate > 0 and
                      isclose(remaining[j], entry["remaining_iterations"], rel_tol=1e-12, abs_tol=1e-8),
                      label + " progress after previous charge")
                remaining[j] -= rate * (PERIOD - fee)
                if remaining[j] < 1e-7:
                    # Final work is capped, so the exact debit on this last
                    # interval is checked via the event, not identifiable from work alone.
                    stats["slot_final_round_charges"] += int(fee > 0)
                    remaining[j] = 0.
                    ended.add(j)
                    active.remove(j)
                    check(jobs[j]["completion_time_s"] == now + PERIOD, label + " completion boundary")
            waiting, old = pending, layout
        check(not trace.readline(), "Trailing slot decisions")
    check(not active and not ended and not old and starts.keys() == jobs.keys(), "Incomplete drain")
    drain_clock = max(job["completion_time_s"] for job in records)
    check(now == max(drain_clock, origin + (manifest["rounds"]-1)*PERIOD), "Extra or missing drain rows")
    check(stats["slot_quiet_rounds"] == manifest["quiet_rounds"] and
          stats["slot_swap_skips"] == manifest["swap_exceptions"], "Wrong quiet or guard count")
    for j, job in jobs.items():
        check(type(job["changes"]) is int and job["changes"] == changes[j]
              and job["debt_s"] == job["remaining_iterations"] == 0
              and job["queue_s"] == waits[j] * PERIOD and job["start_time_s"] == starts[j]
              and job["jct_s"] == job["completion_time_s"] - origin - job["arrive_round"] * PERIOD,
              j + " job ledger")
    stats.update(slot_charges=sum(changes.values()), slot_startups=len(jobs),
                 slot_reconfigs=sum(changes.values())-len(jobs),
                 slot_reconfig_s=stats["slot_charge_s"]-stats["slot_startup_s"])
    return dict(stats)
