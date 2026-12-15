"""Post-decision opportunity diagnostic on audited Task 4.3 execution snapshots.

Condition on Q > 0 after placement, including quiet rounds. Each job holding
n >= 2 cards can hypothetically release n/2 once. H sums these cards. The
quantity sum(min(Q,H))/sum(Q) grants one released card per waiting job.
It includes opportunistic owners and ignores actual restart eligibility,
GPU type, locality, costs, budget, and impacts on donors or their neighbours.
It excludes already idle cards. This is a same-snapshot capacity ceiling for
this hypothetical operation, never a feasible admission rate or a JCT bound.

Unweighted means give every queuing round the same weight. 'wait_weighted'
means weight a round by Q. The running single-card fraction excludes rounds
with nobody running. Pooled job-round counts are also included. Empty ratios
are left blank. The all row sums the submission and drain exposures.
Wait under half and under tenth count waiting job-rounds exposed to the
strict inequalities 2H < Q and 10H < Q, respectively.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path

from task2_8_prepare import digest
from task2_9_analyze import topology
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
import task4_3_matrix as m


PHASES = ("submission", "drain")
COUNTS = ("rounds", "running_job_rounds", "gpu_rounds", "pending_rounds", "waiting_job_rounds",
          "pending_gpu_rounds", "pending_running_job_rounds", "pending_single_job_rounds",
          "pending_without_running_rounds", "wait_without_running", "full_rounds", "full_wait",
          "no_donor_rounds", "no_donor_wait", "full_no_donor_wait", "donor_job_rounds",
          "halving_gpu_rounds", "covered_wait", "one_per_donor_wait", "idle_plus_halving_wait",
          "wait_under_half", "wait_under_tenth")


def add(c, q, widths, capacity):
    """Account for one 300 s interval. Combine all nodes of each job first."""
    used, count = sum(widths), len(widths)
    require(q >= 0 and used <= capacity and all(w in (1, 2, 4, 8, 16) for w in widths),
            "Invalid execution width or occupancy")
    c["rounds"] += 1
    c["running_job_rounds"] += count
    c["gpu_rounds"] += used
    if not q:
        return
    single = widths.count(1)
    donors = count-single
    half = (used-single)//2
    c["pending_rounds"] += 1
    c["waiting_job_rounds"] += q
    c["pending_gpu_rounds"] += used
    c["pending_running_job_rounds"] += count
    c["pending_single_job_rounds"] += single
    c["pending_without_running_rounds"] += int(not count)
    c["wait_without_running"] += q*int(not count)
    c["full_rounds"] += int(used == capacity)
    c["full_wait"] += q*int(used == capacity)
    c["no_donor_rounds"] += int(not donors)
    c["no_donor_wait"] += q*int(not donors)
    c["full_no_donor_wait"] += q*int(used == capacity and not donors)
    c["donor_job_rounds"] += donors
    c["halving_gpu_rounds"] += half
    c["covered_wait"] += min(q, half)
    c["one_per_donor_wait"] += min(q, donors)
    c["idle_plus_halving_wait"] += min(q, capacity-used+half)
    c["wait_under_half"] += q*int(2*half < q)
    c["wait_under_tenth"] += q*int(10*half < q)
    c["weighted_pending"] += q*q
    c["weighted_gpu"] += q*used
    c["weighted_half"] += q*half
    if count:
        c["single_share"] += single/count
        c["weighted_single_share"] += q*single/count


def summarize(c, capacity):
    def ratio(x, n):
        return x/n if n else None

    r, q = c["pending_rounds"], c["waiting_job_rounds"]
    require(0 <= r <= min(q, c["rounds"]) and 0 <= c["pending_gpu_rounds"] <= r*capacity
            and c["pending_running_job_rounds"] == c["pending_single_job_rounds"]+c["donor_job_rounds"]
            and c["pending_gpu_rounds"] == c["pending_single_job_rounds"]+2*c["halving_gpu_rounds"]
            and 0 <= c["one_per_donor_wait"] <= c["covered_wait"] <= c["idle_plus_halving_wait"] <= q
            and 0 <= c["no_donor_wait"] <= c["wait_under_tenth"] <= c["wait_under_half"] <= q
            and c["covered_wait"] <= min(c["halving_gpu_rounds"], q-c["no_donor_wait"])
            and c["full_no_donor_wait"] <= min(c["full_wait"], c["no_donor_wait"]), "Bad opportunity totals")
    return dict(**{k: c[k] for k in COUNTS},
                queue_s=300*q, mean_pending=ratio(q, r),
                wait_weighted_pending=ratio(c["weighted_pending"], q),
                gpu_pct=ratio(100*c["pending_gpu_rounds"], r*capacity),
                wait_weighted_gpu_pct=ratio(100*c["weighted_gpu"], q*capacity),
                running_single_pct=ratio(100*c["single_share"], r-c["pending_without_running_rounds"]),
                wait_weighted_running_single_pct=ratio(100*c["weighted_single_share"], q-c["wait_without_running"]),
                pooled_running_single_pct=ratio(100*c["pending_single_job_rounds"], c["pending_running_job_rounds"]),
                mean_halving_cards=ratio(c["halving_gpu_rounds"], r),
                wait_weighted_halving_cards=ratio(c["weighted_half"], q),
                full_round_pct=ratio(100*c["full_rounds"], r), full_wait_pct=ratio(100*c["full_wait"], q),
                no_donor_round_pct=ratio(100*c["no_donor_rounds"], r),
                no_donor_wait_pct=ratio(100*c["no_donor_wait"], q),
                full_no_donor_wait_pct=ratio(100*c["full_no_donor_wait"], q),
                wait_under_half_pct=ratio(100*c["wait_under_half"], q),
                wait_under_tenth_pct=ratio(100*c["wait_under_tenth"], q),
                halving_coverage_pct=ratio(100*c["covered_wait"], q),
                one_per_donor_pct=ratio(100*c["one_per_donor_wait"], q),
                idle_plus_halving_pct=ratio(100*c["idle_plus_halving_wait"], q))


def ledger(rows, run, counts, capacity):
    """Validate the queue census per job and reconcile totals with the signed physical audit."""
    arrivals, ends = defaultdict(set), defaultdict(set)
    waits, service = Counter(), Counter()
    phases = {name: Counter() for name in PHASES}
    for uid, job in run.jobs.items():
        arrivals[job["arrive_round"]].add(uid)
        t = (job["completion_time_s"]-run.origin)/300
        require(t == int(t), "Non-integral job lifetime")
        ends[int(t)].add(uid)
    cutoff = run.manifest["rounds"]
    stop = max(cutoff, max(ends))
    active = set()
    size = 0
    for t, row in enumerate(rows):
        size += 1
        require(t == row["round"] and row["interval_start_s"] == run.origin+300*t, "Clock drift")
        active.difference_update(ends.get(t, ()))
        active.update(arrivals.get(t, ()))
        pending, running = row["pending"], row["running"]
        queue, assigned = set(pending), {x["job"] for x in running}
        require(len(queue) == len(pending) and len(assigned) == len(running)
                and assigned.isdisjoint(queue) and queue | assigned == active, "Invalid active set")
        if t >= stop:
            require(t == stop and not active, "Unexpected trailing round")
            continue
        waits.update(queue)
        service.update(assigned)
        widths = [sum(a[1] for a in x["nodes"]) for x in running]
        add(phases["submission" if t < cutoff else "drain"], len(queue), widths, capacity)
    require(not active and size == run.metrics["rounds"] == int(counts["rounds"])
            and phases["submission"]["rounds"] == cutoff and phases["drain"]["rounds"] == stop-cutoff,
            "Truncated run or incomplete phase")
    require(all(300*waits[j] == rec["queue_s"] and 300*(waits[j]+service[j]) == rec["jct_s"]
                for j, rec in run.jobs.items()), "Per-job queue duration mismatch")
    pooled = sum(phases.values(), Counter())
    require(pooled["waiting_job_rounds"] == sum(waits.values())
            and pooled["running_job_rounds"] == int(counts["slot_job_rounds"])
            and pooled["gpu_rounds"] == int(counts["slot_gpu_rounds"]), "Physical exposure mismatch")
    return phases


def diagnose(base, arena=m.ARENA):
    plan = m.verify(base, arena)
    audit = m.audit_of(base)
    require(digest(base/"audit.csv") == audit["csv_sha256"], "Changed audit table")
    with (base/"audit.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    record = {r["run"]: r for r in rows}
    paths = {c: m.folder(base, c) for c in m.cells(plan)}
    require(len(paths) == len(record) == len(rows) == plan["cells"] == audit["runs"]
            and record.keys() == audit["files"].keys() == {p.name for p in paths.values()},
            "Incomplete audit coverage")
    capacity = m.hold.CAPACITY
    aggregated = defaultdict(Counter)
    controls = {}
    for cell, path in paths.items():
        pins = audit["files"][path.name]
        info = record[path.name]
        spec = m.source(base, cell)/m.hold.SPEC
        require(all(digest(path/name) == pins[name] for name in
                    ("jobs.json", "run.json", "metrics.json", "rounds.jsonl.gz")), "Changed replay "+path.name)
        run = load_run(path)
        require(all(run.manifest[k] == v and info[k] == str(v) for k, v in cell._asdict().items())
                and run.manifest["topology_sha256"] == digest(spec)
                and sum(width for _, width in topology(spec).values()) == capacity
                and len(run.jobs) == plan["jobs"] == int(info["jobs"]), "Wrong configuration")
        check_pair(run, controls.setdefault(cell.seed, run))
        with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
            phases = ledger(map(loads, stream), run, info, capacity)
        for phase, values in phases.items():
            aggregated[cell.policy, phase].update(values)
    result = []
    for policy in plan["policies"]:
        groups = {p: aggregated[policy, p] for p in PHASES}
        for phase, c in {"all": sum(groups.values(), Counter()), **groups}.items():
            result.append(dict(stage=plan["stage"], mix=30, policy=policy, phase=phase,
                               windows=len(plan["seeds"]), jobs_per_window=plan["jobs"],
                               cluster_gpus=capacity, **summarize(c, capacity)))
    write_csv(base/"opportunity.csv", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=m.BASE)
    parser.add_argument("--arena", type=Path, default=m.ARENA)
    args = parser.parse_args()
    result = diagnose(args.base.resolve(), args.arena.resolve())
    print(result[0]["stage"], len(result), "pooled opportunity rows")
