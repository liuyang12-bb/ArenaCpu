"""Post-hoc Task 4.1 mechanism diagnostics on completed, audited simulations.

No policy or simulator calls. A pair is judged at the final slot boundary of
its own round. Changes by later upgrades are observations, not failed runs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from math import isclose, isfinite
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_audit import require
from task3_3_audit import ORACLE
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_8_audit import same_inputs
from task4_0_diagnostics import effect, size
import task4_1_matrix as m


PHASES = ("submission", "drain")
CARDS = (1, 2, 4, 8, 16)
ACTIONS = ("slot_charge_s", "slot_reconfig_s", "slot_reconfigs", "slot_swap_skips", "slot_decisions",
           "cpu_changed_job_rounds", "ram_changed_job_rounds", "slot_job_rounds", "positive_gpu_trials",
           "nonproductive_trials", "preview_candidates", "preview_node_plans", "arrival_batches",
           "reordered_batches", "first_proposals", "first_accepted", "fit_multiple", "fit_changed",
           "targets", "hits", "fallback_gpu_rounds", "slot_gpu_rounds", "unrated_trials",
           "unsupported_candidates", "rounds", "pair_trials", "pair_commits", "pair_cards",
           "pair_grow", "pair_htc", "pair_preview_rejected", "pair_rounds", "pair_budget_spent")
EVENT = ("round", "step", "kind", "donor", "receiver", "gpu", "source_gpu", "cards", "idle",
         "gain", "budget_before", "budget_after", "local_budget")


def ratio(n, d):
    return n/d if d else None


def records(path):
    with gzip.open(path, "rb") as f:
        yield from map(loads, f)


def after_owners(after, nodes):
    """Collapse physical slots only after checking hardware identity and type."""
    require(after.keys() == nodes.keys(), "Missing physical node")
    owners = {}
    for n, slots in after.items():
        gpu, cap = nodes[n]
        require(len(slots) == cap, "Missing physical slot")
        for job, width in Counter(slots).items():
            if job:
                prev, count = owners.get(job, (gpu, 0))
                require(prev == gpu, "Mixed hardware types")
                owners[job] = gpu, count+width
    return owners


def decision(move, final, policy, cutoff):
    """Compare both intentions against the final owners, independently of trial scores."""
    kind, gpu, cards = move["kind"], move["gpu"], move["cards"]
    expected = {"density": (), "reclaim": ("grow",), "transfer": ("grow", "htc")}
    require(kind in expected[policy] and (move["source_gpu"] == gpu) == (kind == "grow")
            and move["donor"] != move["receiver"] and cards in (1, 2, 4, 8)
            and 0 <= move["idle"] < cards and isfinite(move["gain"]) and move["gain"] > 0,
            "Invalid pair intention")
    wanted = 2*cards if kind == "grow" else cards
    dg, dn = final.get(move["donor"], ("", 0))
    rg, rn = final.get(move["receiver"], ("", 0))
    donor, receiver = (dg, dn) == (gpu, cards), (rg, rn) == (gpu, wanted)
    return dict(phase=PHASES[int(move["round"] >= cutoff)], **{k: move[k] for k in EVENT},
                donor_gpu_after=dg, donor_cards_after=dn, receiver_gpu_after=rg, receiver_cards_after=rn,
                receiver_target_cards=wanted, donor_kept=donor, receiver_kept=receiver,
                both_kept=donor and receiver)


def pair_counts(events):
    n = len(events)
    result = dict(moves=n, move_rounds=len({(e["seed"], e["round"]) for e in events}),
                  donor_cards_released=sum(e["cards"] for e in events),
                  target_shortfall=sum(e["cards"]-e["idle"] for e in events),
                  no_idle_moves=sum(e["idle"] == 0 for e in events),
                  rhd_debit=sum(e["budget_before"]-e["budget_after"] for e in events))
    for role in ("donor", "receiver", "both"):
        key = role+"_kept"
        result[key] = sum(e[key] for e in events)
        result[key+"_pct"] = ratio(100*result[key], n)
    return result


def move_rows(events, policy, mix, seeds):
    """Materialize zeros for policy/phase/kind slices with no commitments."""
    summary, windows = [], []
    for phase in PHASES:
        for kind in ("all", "grow", "htc"):
            subset = [e for e in events if e["phase"] == phase and (kind == "all" or e["kind"] == kind)]
            key = dict(mix=mix, policy=policy, phase=phase, kind=kind)
            summary.append(dict(**key, **pair_counts(subset)))
            for seed in seeds:
                windows.append(dict(**key, seed=seed, **pair_counts([e for e in subset if e["seed"] == seed])))
    return summary, windows


def move_log(path, manifest, nodes):
    require(digest(path/"bridge.json") == manifest["bridge_sha256"]
            and digest(path/"slots.jsonl.gz") == manifest["slots_sha256"], "Changed pair ledger")
    bridge = read_json(path/"bridge.json")
    moves = bridge["moves"]
    stats = bridge["events"]
    require(bridge["arm"] == manifest["policy"] and len(moves) == stats.get("pair_commits", 0)
            and sum(e["cards"] for e in moves) == stats.get("pair_cards", 0)
            and all(sum(e["kind"] == k for e in moves) == stats.get("pair_"+k, 0)
                    for k in ("grow", "htc")), "Inconsistent pair counters")
    by_round = defaultdict(list)
    for move in moves:
        by_round[move["round"]].append(move)
    final = {}
    if moves:
        for slot in records(path/"slots.jsonl.gz"):
            t = slot["round"]
            if t in by_round:
                require(t not in final, "Duplicate decision")
                final[t] = after_owners(slot["after"], nodes)
    require(final.keys() == by_round.keys(), "Missing pair decision")
    return by_round, final


def inspect(rows, jobs, cell, cutoff, moves, final):
    """Count service intervals, not the trailing zero-length settlement snapshot."""
    hist = defaultdict(Counter)
    ever, detail = set(), []
    for i, row in enumerate(rows):
        require(i == row["round"], "Clock mismatch")
        phase = PHASES[int(i >= cutoff)]
        assignments = {}
        for uid in row["pending"]:
            for request in ("all", jobs[uid]["requested_gpus"]):
                hist[phase, request]["waiting"] += 1
        for x in row["running"]:
            uid = x["job"]
            req = jobs[uid]["requested_gpus"]
            n = sum(a[1] for a in x["nodes"])
            require(n in CARDS and uid not in assignments, "Invalid card grant")
            assignments[uid] = x["gpu"], n
            for request in ("all", req):
                c = hist[phase, request]
                c["running"] += 1
                c["gpu_rounds"] += n
                c[f"width_{n}"] += 1
                c["expanded"] += n > req
                c["shrunk"] += n < req
                c["first_grants"] += uid not in ever
                c["first_cards"] += n if uid not in ever else 0
                c["host_limited"] += x["effective_samples_per_s"]+1e-9 < x["gpu_samples_per_s"]
            ever.add(uid)
        if i in moves:
            require(final[i] == assignments, "After slots disagree with execution")
            for e in moves[i]:
                require(e["donor"] in jobs and e["receiver"] in jobs, "Unknown participant")
                detail.append(dict(mix=cell.mix, policy=cell.policy, seed=cell.seed,
                                   **decision(e, final[i], cell.policy, cutoff)))
    require(ever == jobs.keys() and len(detail) == sum(map(len, moves.values())), "Incomplete event history")
    for phase in PHASES:
        c = hist[phase, "all"]
        require(sum(c[f"width_{k}"]*k for k in CARDS) == c["gpu_rounds"], "Card histogram mismatch")
    require(sum(j["jct_s"] for j in jobs.values()) ==
            300*sum(hist[p, "all"][k] for p in PHASES for k in ("running", "waiting")), "Wrong JCT ledger")
    return hist, detail


def width_summary(hist, mix, policy):
    for phase in PHASES:
        for request in ("all", 1, 2, 4):
            c = hist[phase, request]
            keys = ("running", "waiting", "gpu_rounds", "first_grants", "first_cards", "expanded", "shrunk",
                    "host_limited", *(f"width_{n}" for n in CARDS))
            yield dict(mix=mix, policy=policy, phase=phase, requested_gpus=request,
                       **{k: c[k] for k in keys}, mean_cards=ratio(c["gpu_rounds"], c["running"]),
                       mean_first_cards=ratio(c["first_cards"], c["first_grants"]))


def phase_pairs(hist, mix, policy, control, jobs, denominator):
    for phase in PHASES:
        a, b = (hist[p, phase, "all"] for p in (policy, control))
        run = 300*(b["running"]-a["running"])
        wait = 300*(b["waiting"]-a["waiting"])
        yield dict(mix=mix, policy=policy, control=control, phase=phase, jobs=jobs,
                   queue_saved_s=wait/jobs, run_saved_s=run/jobs, saved_s=(run+wait)/jobs,
                   contribution_pp=100*(run+wait)/denominator, gpu_rounds=a["gpu_rounds"],
                   control_gpu_rounds=b["gpu_rounds"], mean_cards=ratio(a["gpu_rounds"], a["running"]),
                   control_mean_cards=ratio(b["gpu_rounds"], b["running"]))


def groups(base, plan, audit, details, mix, tables):
    jobs, buckets, pooled = {}, {}, defaultdict(Counter)
    seeds, policies = plan["seeds"], plan["policies"]
    for p in policies:
        events, rows = [], []
        hist = defaultdict(Counter)
        for seed in seeds:
            cell = m.Cell(mix, 3, 6, seed, p)
            path = m.folder(base, cell)
            pins = audit["files"][path.name]
            for name in ("jobs.json", "run.json", "rounds.jsonl.gz"):
                require(digest(path/name) == pins[name], "Changed "+str(path/name))
            manifest = read_json(path/"run.json")
            require(all(manifest[k] == v for k, v in cell._asdict().items()), "Wrong replay")
            sample = read_json(path/"jobs.json")
            if p == "share":
                jobs[seed,p] = {r["job"]: r for r in sample}
                buckets[seed] = manifest["rounds"]
            else:
                jobs[seed,p] = same_inputs(sample, jobs[seed,"share"])
            require(len(jobs[seed,p]) == plan["jobs"] and buckets[seed] == manifest["rounds"],
                    "Unpaired jobs or cutoff")
            moves, final = {}, {}
            if p in m.ARMS:
                spec = m.source(base, cell)/m.hold.SPEC
                require(digest(spec) == manifest["topology_sha256"], "Topology drift")
                moves, final = move_log(path, manifest, topology(spec))
            local, actions = inspect(records(path/"rounds.jsonl.gz"), jobs[seed,p], cell,
                                     manifest["rounds"], moves, final)
            x = details[path.name]
            require(int(x["pair_commits"]) == len(actions)
                    and int(x["slot_job_rounds"]) == sum(local[k,"all"]["running"] for k in PHASES)
                    and int(x["slot_gpu_rounds"]) == sum(local[k,"all"]["gpu_rounds"] for k in PHASES),
                    "Inconsistent audit counters")
            events.extend(actions)
            rows.append(x)
            for key, counter in local.items():
                hist[key].update(counter)
                pooled[(p,*key)].update(counter)
        tables["widths"].extend(width_summary(hist, mix, p))
        if p in m.ARMS:
            aggregate, individual = move_rows(events, p, mix, seeds)
            tables["moves"].extend(aggregate)
            tables["move_windows"].extend(individual)
            tables["move_detail"].extend(events)
        sums = {k: sum(int(x.get(k) or 0) for x in rows) for k in ACTIONS}
        wall = sum(float(x["scheduler_s"])+float(x.get("host_allocation_wall_s") or 0) for x in rows)
        tables["actions"].append(dict(mix=mix, policy=p, **sums, mean_scheduler_and_quota_ms=1000*wall/sums["rounds"],
                                      fallback_pct=100*sums["fallback_gpu_rounds"]/sums["slot_gpu_rounds"]))
    return jobs, pooled


def decompose(plan, mix, jobs, hist, rates, catalog, tables):
    seeds = plan["seeds"]
    n = len(seeds)*plan["jobs"]
    totals = {k: sum(j["jct_s"] for j in v.values()) for k,v in jobs.items()}

    def total(policy):
        return sum(totals[s,policy] for s in seeds)

    for ref, p in zip(plan["policies"], plan["policies"][1:]):
        pairs = [(totals[s,p], totals[s,ref]) for s in seeds]
        saved = total(ref)-total(p)
        tables["increments"].append(dict(mix=mix, policy=p, control=ref, **effect(pairs),
                                          saved_s=saved/n, share_pp=100*saved/total("share")))
    if plan["stage"] == "dev":
        return  # Density is a placeholder here.
    winner = plan["selection"]["winner"]
    quartiles = defaultdict(list)
    for s in seeds:
        base = jobs[s,"share"]
        order = sorted(base, key=lambda j: (size(base[j], rates, catalog), j))
        require(len(order)%4 == 0, "Unbalanced quartiles")
        for i,j in enumerate(order):
            quartiles[1+4*i//len(order)].append((s,j))
    for ref in ("share", "compact"):
        denominator = total(ref)
        steps = list(phase_pairs(hist, mix, winner, ref, n, denominator))
        tables["phase_pairs"].extend(steps)
        pp = 0.
        for q, members in quartiles.items():
            def avg(p, key):
                return sum(jobs[s,p][j][key] for s,j in members)/len(members)
            a,b = avg(winner,"jct_s"), avg(ref,"jct_s")
            wait = avg(ref,"queue_s")-avg(winner,"queue_s")
            contribution = 100*(b-a)*len(members)/denominator
            pp += contribution
            tables["sizes"].append(dict(mix=mix, policy=winner, control=ref, quartile=q, jobs=len(members),
                                        mean_jct_s=a, control_mean_jct_s=b, gain_pct=100*(1-a/b),
                                        queue_saved_s=wait, run_saved_s=b-a-wait, contribution_pp=contribution))
        require(isclose(pp, 100*(1-total(winner)/denominator), abs_tol=1e-8)
                and isclose(pp, sum(r["contribution_pp"] for r in steps), abs_tol=1e-8),
                "Quartile or phase accounting mismatch")


def diagnose(base):
    plan, report, audit = (read_json(base/name) for name in ("freeze.json", "analysis.json", "audit.json"))
    require(report["audit_sha256"] == digest(base/"audit.json") and audit["csv_sha256"] == digest(base/"audit.csv")
            and report["freeze_sha256"] == audit["freeze_sha256"] == digest(base/"freeze.json")
            and plan["stage"] == report["stage"] and audit["complete_matrix"]
            and not audit["budget_violations"] and not audit["rate_mismatches"], "Changed or incomplete analysis")
    require(digest(CATALOG) == plan["oracle"]["catalog_sha256"] and
            digest(ORACLE/"gpu_rates.json") == plan["oracle"]["gpu_rates_sha256"], "Profile drift")
    with (base/"audit.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    details = {x["run"]: x for x in rows}
    require(len(details) == len(rows) == plan["cells"] == len(m.cells(plan))
            and details.keys() == audit["files"].keys() and plan["policies"][:2] == ["share","compact"],
            "Wrong run coverage")
    rates, catalog = read_json(ORACLE/"gpu_rates.json"), read_json(CATALOG)
    tables = defaultdict(list)
    for mix in plan["mixes"]:
        jobs, hist = groups(base, plan, audit, details, mix, tables)
        decompose(plan, mix, jobs, hist, rates, catalog, tables)
    files = {}
    for name, rows in tables.items():
        path = base/(name+".csv")
        if rows:
            write_csv(path, rows)
        elif name == "move_detail":
            keys = ("mix", "policy", "seed", "phase", *EVENT, "donor_gpu_after", "donor_cards_after",
                    "receiver_gpu_after", "receiver_cards_after", "receiver_target_cards", "donor_kept",
                    "receiver_kept", "both_kept")
            path.write_text(",".join(keys)+"\n", encoding="utf8")
        else:
            continue
        files[path.name] = digest(path)
    info = dict(stage=plan["stage"], post_hoc=True, output_sha256=files,
                analysis_sha256=digest(base/"analysis.json"), source_sha256=digest(Path(__file__)),
                inherited_sha256=digest(Path(__file__).with_name("task4_0_diagnostics.py")),
                increments="Adjacent available variants with exploratory whole-window paired intervals.",
                sizes="Within-window quartiles of predicted initial single-card time. Positive means saved.",
                widths="Active job-rounds grouped by requested and assigned cards. First grants count each job once.",
                phase_pairs="Winner versus each control. Submission uses rounds before the frozen cutoff. "
                            "Residence savings and contributions are normalized by all jobs and control JCT.",
                moves="Committed pairs only. Each event uses the final slot owners in its own round. "
                      "Donor intent is target type with cards remaining. Receiver intent is target type with "
                      "twice cards for grow or cards for htc. Later ordinary upgrades may change either intent. "
                      "Percentages divide by pair count. Empty samples are blank. Gain is a forecast, not JCT.")
    write_json(base/"diagnostics.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=m.BASE)
    diagnose(parser.parse_args().base.resolve())
