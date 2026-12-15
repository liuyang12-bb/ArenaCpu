"""Cross-check the Task 3.4 decision logs without replaying any execution rounds."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
from math import isclose, isfinite
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_2_audit import ARENA, SPEC
from task3_2_validate import code
from task3_3_audit import ORACLE, load_rates
from task3_3_load import write_csv
from task3_4_audit import POLICIES


EPS = 1e-8
ADMISSION = ("admit", "combined")
RECOVERY = ("recover", "combined")
FIELDS = """
failed first_failures attempts offer forecasts prefer_wait veto accepted_arrivals accepted_restarts
tracked_jobs upgrade_steps_with_candidates upgrade_candidates option option_steps option_jobs pending_options
bonus_options applied_options applied_s selected_options selected_bonus selected_applied changed_steps
peer_loss_options peer_loss_s selected_peer_loss_s speedups selected_speedups
cpu_headroom cpu_headroom_no_speedup cpu_headroom_speedup selected_cpu_headroom
selected_cpu_headroom_no_speedup selected_cpu_headroom_speedup after_cpu_headroom
old_net_s new_net_s net_delta_s paired_own_steps old_own_s new_own_s own_delta_s paired_peer_loss_delta_s
""".split()


def verify(actual, expected, field):
    require(isfinite(actual) and isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-8),
            f"Incorrect {field}: {actual} vs {expected}")


def check_path(e, job, policy):
    """Check path arithmetic given the recorded release estimates."""
    f = e["forecast"]
    age = e["round"] - job["arrive_round"]
    require(e["age_rounds"] == age and age >= 0 and (not e["restart"] or f is None),
            "Unexpected age or restart forecast")
    prefer = False
    if f is not None:
        wait, restore = f["wait_s"], f["restore_s"]
        require(wait >= 300 and restore >= wait + 300 and not wait % 300 and not restore % 300
                and 0 <= f["current_free"] <= 1280 and min(f["pending_cards"], f["other_shortfall"]) >= 0
                and f["visible_releases"] > 0, "Invalid release horizons")
        work = e["remaining_iterations"] * job["batch"]
        full, low = e["target_rate"], e["after"]["rate"]
        setup, switch = e["after"]["tune_s"], min(10 * job["requested_gpus"], 40)
        early = min(work, low * max(restore - setup, 0))
        delay = wait + switch + work / full
        stay = setup + work / low
        upgrade = stay if early == work else restore + switch + (work - early) / full
        expected = dict(small_charge_s=setup, full_charge_s=switch, early_samples=early,
                        wait_finish_s=delay, low_finish_s=stay, switch_finish_s=upgrade,
                        shrink_finish_s=min(stay, upgrade))
        for k, value in expected.items():
            verify(f[k], value, k)
        prefer = min(stay, upgrade) > delay + EPS
    veto = policy in ADMISSION and age == 0 and not e["restart"] and prefer
    require(e["prefer_wait"] == prefer and e["accepted"] == (not veto), "Incorrect admission decision")
    return veto


def check_plan(plan, rec, host, nodes, rates):
    rows = plan["nodes"]
    require(rows and len({n for n, *_ in rows}) == len(rows), "Invalid plan nodes")
    width = rows[0][1]
    gpu = plan["gpu"]
    ceiling = []
    for n, k, c, m in rows:
        kind, cap = nodes[n]
        require(gpu == kind and k == width and k > 0 and c > 0 and m > 0, "Invalid forecast layout")
        used = round(k * cap * host.cpu / c)
        require(k <= used <= cap, "Impossible shared occupancy")
        c0, m0 = host.node_share(cap, used, k)
        verify(c, c0, "shared CPU")
        verify(m, m0, "shared RAM")
        ceiling.append((n, k, host.cpu * cap, m))
    size = len(rows)
    require(plan["cards"] == width * size, "Wrong plan size")
    key = f"{size}_{gpu}_{size}_n_{width}_d"
    rate = rates[rec["model_key"]][key][0]
    supply = host.limit(rec, rows)
    for k, expected in dict(gpu_rate=rate, host_rate=supply, rate=min(rate, supply),
                            cpu_only_ceiling=min(rate, host.limit(rec, ceiling)),
                            tune_s=min(10 * width * size, 40)).items():
        verify(plan[k], expected, k)


def check_option(e, policy, stats):
    before, after = e["before"], e["after"]
    target, credit, own, net = (e[k] for k in ("target_rate", "credit_s", "own_s", "net_s"))
    loss = e["peer_loss_s"]
    require(all(map(isfinite, (credit, own, net, loss))) and credit >= 0 and loss >= 0
            and net + loss + EPS >= own, "Invalid credit or peer impact")
    require(e["pending"] >= 0 and (not e["pending"] or after["cards"] <= before["cards"]),
            "Expanded while the queue was protected")
    faster = after["rate"] > before["rate"] + EPS
    bonus = 0.
    if faster and before["rate"] < target - EPS:
        bonus = max(0., min(credit, own, net))
    applied = bonus if policy in RECOVERY else 0.
    verify(e["bonus_s"], bonus, "bonus")
    verify(e["applied_s"], applied, "applied bonus")
    headroom = before["cpu_only_ceiling"] > before["rate"] + EPS
    selected = e["selected"]
    stats.update(dict(option=1, pending_options=int(e["pending"] > 0), selected_options=selected,
                      bonus_options=bonus > 0, applied_options=applied > 0, applied_s=applied,
                      selected_bonus=selected and bonus > 0, selected_applied=selected and applied > 0,
                      peer_loss_options=loss > EPS, peer_loss_s=loss, selected_peer_loss_s=loss * selected,
                      speedups=faster, selected_speedups=selected and faster,
                      cpu_headroom=headroom, cpu_headroom_no_speedup=headroom and not faster,
                      cpu_headroom_speedup=headroom and faster, selected_cpu_headroom=selected and headroom,
                      selected_cpu_headroom_no_speedup=selected and headroom and not faster,
                      selected_cpu_headroom_speedup=selected and headroom and faster,
                      after_cpu_headroom=after["cpu_only_ceiling"] > after["rate"] + EPS))


def check_step(d, options, stats):
    """Use the actual candidate list and Arena gain tie break, including untracked candidates."""
    candidates = d["candidates"]
    eligible = [i for i, c in enumerate(candidates) if c[2] is not None]
    final = max(eligible, key=lambda i: (candidates[i][2], candidates[i][1]), default=None)
    require(final == d["selected"], "Wrong weighted winner")
    require(d["arena"] == max(range(len(candidates)), key=lambda i: candidates[i][1]),
            "Wrong Arena reference")
    stats.update(dict(upgrade_steps_with_candidates=1, upgrade_candidates=len(candidates)))
    if not options:
        return
    stats["option_steps"] += 1
    net = {i: (options[i]["net_s"] if i in options else candidates[i][2]) for i in eligible}
    old = max(eligible, key=lambda i: (net[i], candidates[i][1]))
    for i, e in options.items():
        verify(candidates[i][2], net[i] + e["applied_s"], "candidate score")
        require(e["original_pick"] == candidates[old][0] and e["final_pick"] == candidates[final][0]
                and e["previous"] == (i == old) and e["selected"] == (i == final),
                "Option winner disagrees with decisions")
        if i == final:
            require(d["nodes"] == [node[:2] for node in e["after"]["nodes"]], "Selected layout differs")
    if final == old:
        return
    require(final in options and options[final]["applied_s"] > 0, "Changed winner without bonus")
    stats.update(dict(changed_steps=1, old_net_s=net[old], new_net_s=net[final],
                      net_delta_s=net[final] - net[old]))
    if old in options:
        a, b = options[old], options[final]
        stats.update(dict(paired_own_steps=1, old_own_s=a["own_s"], new_own_s=b["own_s"],
                          own_delta_s=b["own_s"] - a["own_s"],
                          paired_peer_loss_delta_s=b["peer_loss_s"] - a["peer_loss_s"]))

def events(run, stream, admissions, host, nodes, rates, stats):
    """Associate each offer with its failed fit and check successful offers in order."""
    policy = run.manifest["policy"]
    seen, remaining, credits, admitted, options = set(), {}, {}, {}, []
    prev, last = None, -1
    for e in stream:
        t, j, kind = e["round"], e["job"], e["kind"]
        rec = run.jobs[j]
        requested = rec["requested_gpus"]
        require(last <= t < run.metrics["rounds"] and rec["arrive_round"] <= t
                and run.origin + 300 * t < rec["completion_time_s"] and requested == e["requested"]
                and 0 < e["remaining_iterations"] <= remaining.get(j, rec["input_iter"]),
                "Unexpected event time, request or remaining work")
        remaining[j], last = e["remaining_iterations"], t
        if kind == "failed":
            require(e["first"] == (j not in seen) and e["reference"] == rec["reference_device_key"]
                    and e["current"] > 0 and e["pending"] >= 0, "Invalid failed fit")
            stats.update(dict(failed=1, first_failures=int(j not in seen),
                              attempts=int(4 * (e["current"] // 2) >= requested)))
            seen.add(j)
            prev = e
            continue
        require(kind in ("offer", "option"), "Unknown monitor event")
        target = min(rec["input_iter"] * rec["batch"] / rec["reference_seconds"],
                     rec["k_samples_per_s"] * host.fraction(rec["template"], host.cpu, host.ram))
        verify(e["target_rate"], target, "target rate")
        check_plan(e["after"], rec, host, nodes, rates)
        if kind == "offer":
            require(prev and all(prev[k] == e[k] for k in ("job", "round", "restart", "remaining_iterations")),
                    "Offer without a matching failed fit")
            tried = prev["current"] // 2
            plan = e["after"]
            require(requested <= 4 * plan["cards"] <= 4 * tried, "Bad retry width")
            veto = check_path(e, rec, policy)
            stats.update(dict(offer=1, forecasts=e["forecast"] is not None, prefer_wait=e["prefer_wait"], veto=veto))
            if not veto:
                a = next(admissions, None)
                expected = dict(job=j, round=t, restart=e["restart"], requested=requested, current=prev["current"],
                                tried=tried, allocated=plan["cards"], gpu=plan["gpu"],
                                layout=[x[1] for x in plan["nodes"]])
                require(a and all(a[k] == v for k, v in expected.items())
                        and 0 <= a["budget_out"] <= a["budget_in"], "Admission does not match offer")
                stats["accepted_restarts" if e["restart"] else "accepted_arrivals"] += 1
                admitted.setdefault(j, t)
        else:
            require(j in admitted, "Restoration option before admission")
            check_plan(e["before"], rec, host, nodes, rates)
            credit = credits.setdefault((t, j), 0. if admitted[j] == t else e["credit_s"])
            verify(e["credit_s"], credit, "same-round credit")
            check_option(e, policy, stats)
            options.append(e)
        prev = None
    require(next(admissions, None) is None, "Unexpected admission")
    stats.update(dict(tracked_jobs=len(admitted), option_jobs=len({e["job"] for e in options})))
    return admitted, options


def reconcile(stream, options, admitted, policy, stats):
    # The scheduler emits one upgrade record per step with candidates. Steps
    # without candidates have no decision log row. Match tracked aliases, in order.
    groups = iter(groupby(options, key=lambda e: e["step"]))
    last = 0
    for d in stream:
        if d["kind"] == "arrival":
            continue
        require(d["kind"] == "upgrade", "Unknown decision type")
        indexes = [i for i, (job, _, score) in enumerate(d["candidates"])
                   if score is not None and job in admitted and admitted[job] <= d["round"]]
        index = {}
        if indexes:
            step, rows = next(groups, (None, ()))
            require(step is not None and last < step <= policy["upgrade_steps"], "Missing or invalid option step")
            last = step
            entries = list(rows)
            require(len(entries) == len(indexes), "Missing option in upgrade")
            index = dict(zip(indexes, entries))
            require(all(e["round"] == d["round"] and e["job"] == d["candidates"][i][0]
                        for i, e in index.items()), "Option and decision do not align")
        check_step(d, index, stats)
    require(next(groups, None) is None, "Unused restoration options")
    require(stats["upgrade_steps_with_candidates"] == policy.get("upgrade_with_options", 0)
            and stats["upgrade_candidates"] == policy.get("upgrade_candidates", 0), "Upgrade count mismatch")


def verify_counts(policy, stats):
    counters, retry = policy["intervention"], policy["retry"]
    for k in ("failed", "offer", "option", "veto", "changed_steps"):
        require(counters.get(k, 0) == stats[k], f"Intervention counter {k} differs")
    for k in ("attempts", "accepted_arrivals", "accepted_restarts"):
        require(retry.get(k, 0) == stats[k], f"Retry counter {k} differs")
    accepted = stats["accepted_arrivals"] + stats["accepted_restarts"]
    require(stats["offer"] == accepted + stats["veto"] and stats["veto"] <= retry.get("failed", 0)
            and stats["attempts"] == accepted + retry.get("failed", 0) + retry.get("rejected", 0),
            "Unbalanced retry or veto counts")


def inspect(path, nodes, rates):
    run = load_run(path)
    m = run.manifest
    name = m["policy"]
    require(name in POLICIES and m["task34_sha256"] == code("task3_4_run"), "Unexpected launcher or policy")
    policy = read_json(path / "policy.json")
    monitored = name not in ("share", "host_rank") and not m["shadow"]
    monitor = path / "events.jsonl.gz"
    require(monitor.is_file() == monitored and ("intervention" in policy) == monitored, "Wrong monitor artifacts")
    if not m["shadow"]:
        require(m["intervention_sha256"] == code("task3_4_policy"), "Changed intervention code")
    stats = Counter()
    admitted, options = {}, []
    sources = ["run.json", "jobs.json", "policy.json", "decisions.jsonl.gz", "metrics.json"]
    if monitored:
        sources.extend(["events.jsonl.gz", "admissions.jsonl"])
        host = HostModel(read_json(CATALOG), "share", m["cpu"], m["ram"], m["input_map"])
        with gzip.open(monitor, "rb") as stream, (path / "admissions.jsonl").open(encoding="utf8") as f:
            admitted, options = events(run, map(json.loads, stream), map(json.loads, f), host, nodes, rates, stats)
    with gzip.open(path / "decisions.jsonl.gz", "rb") as stream:
        reconcile(map(json.loads, stream), options, admitted, policy, stats)
    if monitored:
        verify_counts(policy, stats)
    require(not stats.keys() - set(FIELDS), "Unreported decision counter")
    row = dict(run=run.name, policy=name, cpu=m["cpu"], seed=m["seed"], skip_rounds=m["skip_rounds"],
               submission_rounds=m["rounds"], monitored=monitored, **{k: stats[k] for k in FIELDS})
    return row, {key: digest(path / key) for key in sources}


def audit(runs, out, arena=ARENA, oracle=ORACLE):
    meta, rates = load_rates(arena, oracle)
    nodes = topology(arena / SPEC)
    rows, hashes = [], {}
    grouped = defaultdict(list)
    for path in sorted(p for p in runs.iterdir() if p.is_dir()):
        try:
            row, hashes[path.name] = inspect(path, nodes, rates)
        except Exception as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        rows.append(row)
        grouped[tuple(row[k] for k in ("skip_rounds", "submission_rounds", "cpu", "policy"))].append(row)
    require(rows, "No runs found")
    groups = []
    for (skip, rounds, cpu, name), batch in sorted(grouped.items()):
        require(len({x["seed"] for x in batch}) == len(batch), "Repeated seed")
        groups.append(dict(skip_rounds=skip, submission_rounds=rounds, cpu=cpu, policy=name, cells=len(batch),
                           seeds=sorted(x["seed"] for x in batch), **{k: sum(x[k] for x in batch) for k in FIELDS}))
    result = dict(cells=len(rows), groups=groups, runs=rows, artifact_sha256=hashes,
                  auditor_sha256=code("task3_4_decisions"), gpu_rates_sha256=meta["gpu_rates_sha256"],
                  coverage="Only instrumented retry policies have monitor events. Counts sum over repeated labels.",
                  validation="Recomputes path arithmetic, placements, bonuses, and original/weighted winners. "
                             "Release horizons, progress credits and per-job deltas are logged inputs. "
                             "No rounds are replayed.",
                  meaning="Options are evaluated candidates, not distinct jobs. Speedups use predicted shared rates. "
                          "CPU headroom compares the pre-upgrade ceiling at fixed RAM with the initial rate. "
                          "Ceilings cannot all be realized simultaneously. Peer loss is gross predicted loss. "
                          "Net changes sum only over changed winners. Own and peer differences additionally "
                          "require both winners to have monitor events. Deltas equal new minus old.")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "decisions.csv", rows)
    write_json(out / "decision_audit.json", result)
    print("Verified", len(rows), "runs,", sum(r["option"] for r in rows), "tracked candidates")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--oracle", type=Path, default=ORACLE)
    audit(**vars(p.parse_args()))
