"""Audit Task 4.2 native execution, paired upgrades, two-leg swaps and reused controls."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from math import fsum, isfinite
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import load_run, signature
from task3_1_audit import require
from task3_2_validate import code
from task3_3_audit import ORACLE
from task3_3_load import write_csv
from task3_8_analysis import FILES, PAIRED_INPUTS
from task3_8_audit import same_inputs
from task3_9_audit import native
from task3_9_slots import LIMITS, UPGRADE, occupancy, unique
import task4_2_matrix as m


KINDS = {"transfer": {"grow", "htc"}, "cross": {"htc"}, "swap": {"swap"},
         "balance": {"grow", "htc", "swap"}, "burst": {"grow", "htc", "swap"}}
PAIR_COUNTS = ("pair_trials", "pair_commits", "pair_cards", "pair_grow", "pair_htc", "pair_swap")
PAIR_SUMS = (*PAIR_COUNTS, "pair_rounds", "pair_gain_sum", "pair_budget_spent", "pair_saved_s", "pair_commit_searches")


def count(stats, key):
    value = stats.get(key, 0)
    require(type(value) is int and value >= 0, "Invalid count: " + key)
    return value


def policy_checks(arm, stats):
    require(arm in ("share", "compact", "transfer", *m.ARMS), "Unknown arm")
    require(not count(stats, "alternate_attempts"), "Extra search")
    for k in ("arrival_batches", "reordered_batches", "fit_multiple", "preview_candidates",
              "fit_service_calls", "positive_gpu_trials", "first_accepted", "first_proposals", *PAIR_COUNTS):
        count(stats, k)
    require(count(stats, "first_accepted") <= count(stats, "first_proposals"), "Impossible proposal counts")
    if arm == "share":
        require(not count(stats, "first_proposals"), "Share redirected an arrival")
    else:
        require(count(stats, "reordered_batches") <= count(stats, "arrival_batches") <= stats["slot_decisions"],
                "Invalid new-job order counts")
        require(count(stats, "preview_candidates") >= 2*count(stats, "fit_multiple"), "Missing fit previews")
    require(max(count(stats, "burst_accepted"), count(stats, "burst_smaller")) <= count(stats, "burst_proposals"),
            "Impossible burst counts")
    if arm != "burst":
        require(not count(stats, "burst_proposals"), "Unexpected burst proposal")
    if arm not in KINDS:
        require(not any(count(stats, k) for k in PAIR_COUNTS), "Exchange forbidden on this arm")
    if arm not in ("balance", "burst"):
        require(not count(stats, "pair_time_rejected"), "Unexpected time filter")
    for kind in ("grow", "htc", "swap"):
        require(kind in KINDS.get(arm, ()) or count(stats, "pair_"+kind) == 0, "Forbidden exchange counter")


def check_round(moves, decision, nodes, jobs, arm):
    """Use final physical slots and count the ordinary actions still possible after each pair."""
    phases = [p["counts"] for p in decision["phases"] if p["name"] == UPGRADE]
    require(len(phases) == 1 and decision["limits"] == LIMITS, "Missing or duplicate upgrade phase")
    commits = count(phases[0], "commits")
    steps = commits + len(moves)
    require(len(moves) <= commits and steps <= LIMITS["upgrades"], "Upgrade step budget exceeded")
    if not moves:
        return steps
    require(arm in KINDS, "Unexpected paired upgrade")
    if arm in m.ARMS:
        # All upgrades require a native search. A swap also searches the donor placement.
        require(count(phases[0], "searches") >= commits+sum(x["kind"]=="swap" for x in moves),
                "Missing swap migration search")
    table = decision["after"]
    layout = occupancy(table, nodes, "paired upgrade")
    capacities, idle = Counter(), Counter()
    for node, (gpu, width) in nodes.items():
        capacities[gpu] += width
        idle[gpu] += table[node].count("")
    busy = set()
    budget, step = LIMITS["global_eta"], 0
    for move in moves:
        for k in ("step", "round", "cards", "idle", "budget_before", "budget_after", "local_budget"):
            require(type(move[k]) is int, "Invalid move field: " + k)
        require(move["round"] == decision["round"] and step+2 <= move["step"] <= steps,
                "Invalid exchange clock or step")
        before, after, local = (move[k] for k in ("budget_before", "budget_after", "local_budget"))
        mid = before if arm == "transfer" else move.get("budget_mid")
        require(type(mid) is int and (move["kind"] == "swap" or before == mid),
                "Missing or unexpected intermediate balance")
        require(local == LIMITS["local_eta"] and 0 <= after <= mid <= before <= budget
                and before-mid <= local and mid-after <= local
                and LIMITS["global_eta"]-after <= count(phases[0], "peak_pass_debit")
                and (move["step"] > step+2 or before == budget), "Inconsistent migration budget")
        budget, step = after, move["step"]
        a, b = move["donor"], move["receiver"]
        require(a != b and all(x in jobs and x in layout and x not in busy for x in (a,b)),
                "Unknown, inactive or repeated exchange participant")
        busy.update((a,b))
        g, src, n, kind = (move[k] for k in ("gpu", "source_gpu", "cards", "kind"))
        require(kind in KINDS[arm], "Disallowed exchange kind")
        prior_width = {"grow": 3, "htc": 2, "swap": 1}[kind]*n
        require(g in capacities and src in capacities and (src == g) == (kind == "grow")
                and n in (1,2,4,8) and 0 <= move["idle"] < n and capacities[src] >= n
                and capacities[g] >= prior_width + move["idle"],
                "Inconsistent exchange type, width or free cards")
        gain = move["gain"]
        require(type(gain) in (float,int) and isfinite(gain) and gain > 1e-12, "Invalid projected gain")
        for key in ("saved_s", "donor_saved_s", "receiver_saved_s"):
            if key in move:
                require(type(move[key]) in (float,int) and isfinite(move[key]), "Invalid projected time savings")
        if arm in ("balance", "burst"):
            saved = move.get("saved_s")
            require(saved is not None and saved > 1e-9, "Invalid projected time savings")

    # Each participant may still double or switch type in ordinary commits, but may not pair twice.
    minimum, later = 0, 0
    for move in reversed(moves):
        ordinary = steps - move["step"] - 2*later
        g, n = move["gpu"], move["cards"]
        donor_type = move["source_gpu"] if move["kind"]=="swap" else g
        receiver_width = n*2 if move["kind"]=="grow" else n
        for uid, width, device in ((move["donor"], n, donor_type), (move["receiver"], receiver_width, g)):
            final = sum(layout[uid].values())
            types = {nodes[node][0] for node in layout[uid]}
            require(len(types)==1 and final in (1,2,4,8,16) and final >= width, "Impossible final width")
            minimum += (final//width).bit_length()-1 + int(device not in types)
        require(minimum <= ordinary, "Final layout unreachable with remaining ordinary upgrades")
        # A grow or equal-width swap conserves free cards by type. HTC frees source cards.
        if not ordinary:
            require(idle[g] == move["idle"], "Final free cards contradict exchange")
            if move["kind"] == "htc":
                idle[move["source_gpu"]] -= n
                require(idle[move["source_gpu"]] >= 0, "Missing released source cards")
        later += 1
    return steps


def exchange_totals(arm, moves, stats, decisions, nodes, jobs):
    require(isinstance(moves, list), "Expected move list")
    grouped = defaultdict(list)
    last = -1
    for move in moves:
        require(isinstance(move, dict) and type(move.get("round")) is int and 0 <= move["round"]
                and move["round"] >= last, "Unordered exchange rounds")
        last = move["round"]
        grouped[last].append(move)
    peak = paired = trial_limit = 0
    for decision in decisions:
        block = grouped.pop(decision["round"], [])
        steps = check_round(block, decision, nodes, jobs, arm)
        peak = max(peak, steps)
        # One extra candidate per iteration, plus at most one final unsuccessful scan.
        trial_limit += steps - len(block) + int(steps+2 <= LIMITS["upgrades"])
        paired += int(bool(block))
    require(not grouped, "Exchange outside a scheduling decision")
    kinds = Counter(move["kind"] for move in moves)
    out = dict(pair_commits=len(moves), pair_grow=kinds["grow"], pair_htc=kinds["htc"],
               pair_swap=kinds["swap"],
               pair_cards=sum(move["cards"] for move in moves), pair_trials=count(stats, "pair_trials"))
    rejected = count(stats,"pair_preview_rejected") + count(stats,"pair_time_rejected")
    require(len(moves)+rejected <= out["pair_trials"] <= trial_limit
            and all(count(stats,k)==v for k,v in out.items()),
            "Inconsistent exchange counters")
    out.update(peak_upgrade_steps=peak, pair_rounds=paired, pair_gain_sum=fsum(move["gain"] for move in moves),
               pair_commit_searches=len(moves)+kinds["swap"],
               pair_saved_s=fsum(x.get("saved_s", 0.) for x in moves),
               pair_budget_spent=sum(move["budget_before"]-move["budget_after"] for move in moves))
    return out


def check_moves(path, run, stats, nodes):
    arm = run.manifest["policy"]
    if arm not in KINDS:
        stats.update(dict.fromkeys(PAIR_SUMS, 0), peak_upgrade_steps=stats["peak_upgrades"])
        return
    with (path/"bridge.json").open(encoding="utf8") as f:
        bridge = json.load(f, object_pairs_hook=unique)
    with gzip.open(path/"slots.jsonl.gz", "rt", encoding="utf8") as stream:
        decisions = (json.loads(line, object_pairs_hook=unique) for line in stream)
        stats.update(exchange_totals(arm, bridge["moves"], stats, decisions, nodes, run.jobs))


def aggregate(rows):
    return dict(**{k:sum(r[k] for r in rows) for k in PAIR_SUMS},
                peak_upgrade_steps=max(r["peak_upgrade_steps"] for r in rows))


def check_archive(path, base, policy, files, archived):
    if policy == "share":
        if archived:
            require(archived.get(path.name) == files, "Reused Share changed")
    elif path.parent.parent != base:
        require(policy in ("compact", "transfer") and archived.get(path.name) == files,
                "Reused policy or files changed")


def inspect(cell,base,jobs,controls,archived):
    path=m.folder(base,cell)
    ref=m.folder(base,cell._replace(policy="share"))
    files={k:digest(path/k) for k in FILES}
    inputs=m.source(base,cell)
    nodes=topology(inputs/m.hold.SPEC)
    run,control=load_run(path),load_run(ref)
    info=run.manifest
    require(signature(info,cell._fields)==tuple(cell) and info["freeze_sha256"]==digest(path.parent.parent/"freeze.json")
            and signature(info,PAIRED_INPUTS)==signature(control.manifest,PAIRED_INPUTS)
            and run.origin==control.origin and info["rounds"]==control.manifest["rounds"] and
            info["ram"]==62.5 and info["supply"]==1.1 and len(run.jobs)==jobs and
            sum(n for _,n in nodes.values())==128 and not info["capped"],"Unpaired run")
    same_inputs(list(run.jobs.values()),control.jobs)
    check_archive(path,base,cell.policy,files,archived)
    if cell.policy=="share":
        require(all(digest(path/k)==v for k,v in controls[path.name].items()),"Control artifacts changed")
    else:
        require(read_json(path/"complete.json")==dict(run_sha256=files["run.json"],
                freeze_sha256=info["freeze_sha256"]),"Unfinished run")
    for k in ("overhead","arena_commit","catalog_sha256","arena_db_sha256","fast_quiet","fast",
              "input_map","executor_sha256","fast_sha256","guard_sha256","capped"):
        require(info[k]==control.manifest[k],"Changed "+k)
    stats=native(path,run,nodes,read_json(ORACLE/"gpu_rates.json"),read_json(CATALOG))
    policy_checks(cell.policy,stats)
    require(count(stats,"burst_proposals")+count(stats,"first_proposals") <= jobs,
            "More opening proposals than arrivals")
    check_moves(path,run,stats,nodes)
    evidence=run.metrics["gpu_rounds_by_lookup"]
    return dict(run=path.name,**cell._asdict(),jobs=jobs,rounds=run.metrics["rounds"],
                scheduler_s=run.metrics["schedule_total_wall_s"],exact_gpu_rounds=evidence.get("exact",0),
                fallback_gpu_rounds=evidence.get("native_fallback",0),**stats),files


def audit(base,arena,workers):
    require(workers>0,"Workers must be positive")
    frozen=m.verify(base,arena)
    cells=m.cells(frozen)
    ref=read_json(m.archive(base,cells[0])/"audit.json")
    controls={r["run"]:r["artifact_sha256"] for r in ref["runs"]}
    archived=m.archive_files(base,frozen["stage"])
    require(bool(archived)==bool(frozen["archived"]),"Missing or unexpected archive")
    require(digest(m.archive(base,cells[0])/"audit.json")==frozen["control_audit_sha256"]
            and len(controls)==len(ref["runs"]),"Unpinned controls")
    require(len(cells)==frozen["cells"]==len(set(cells)), "Incomplete or duplicate plan")
    actual={p for p in (base/"runs").iterdir() if p.is_dir()}
    require(actual=={m.folder(base,c) for c in cells if m.folder(base,c).parent==base/"runs"},
            "Missing or extra run directory")
    call=partial(inspect,base=base,jobs=frozen["jobs"],controls=controls,archived=archived)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=list(pool.map(call,cells))
    rows=[r for r,_ in data]
    require(len({r["run"] for r in rows})==len(cells),"Duplicate artifact name")
    keys=dict.fromkeys(k for r in rows for k in r)
    write_csv(base/"audit.csv",[keys | r for r in rows])
    summary=dict(complete_matrix=True,freeze_sha256=digest(base/"freeze.json"),
                 pair_totals=aggregate(rows),
                 pair_by_policy={arm:aggregate([r for r in rows if r["policy"]==arm]) for arm in frozen["policies"]},
                 files={r["run"]:d for r,d in data},runs=len(cells),jobs=sum(r["jobs"] for r in rows),
                 rounds=sum(r["rounds"] for r in rows),budget_violations=0,rate_mismatches=0,
                 csv_sha256=digest(base/"audit.csv"),control_audit_sha256=frozen["control_audit_sha256"],
                 auditors={n:code(n) for n in ("task4_2_audit","task3_9_audit","task3_9_slots",
                                                "task3_8_audit","task3_2_audit","task3_1_audit")})
    write_json(base/"audit.json",summary)
    print(frozen["stage"],len(data),"slot-checked,",summary["jobs"],"jobs",summary["rounds"],"rounds")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    p.add_argument("--arena",type=Path,default=m.ARENA)
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    audit(a.base.resolve(),a.arena.resolve(),a.workers)
