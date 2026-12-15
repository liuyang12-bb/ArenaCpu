"""Count committed growth, GPU-hours, service recovery and CPU filter outcomes.

Use the Task 3.4 episode ledger for the two archived controls. New policies replay
the original episode accountant on actual rounds, without writing transitions.
An expansion is a change between consecutive committed running allocations for
one job. A change at resume is included and also counted separately.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from math import isclose
from pathlib import Path
from statistics import fmean, median

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_2_audit import ARENA, SPEC
from task3_3_load import write_csv
from task3_4_episodes import follow
from task3_4_history import INTERVAL, loads
from task3_5_audit import NEW, WINDOWS, arguments, dirname, parser
from task3_5_policy import CPU_FIRST, EPS, layout, same_contract

ARCHIVED = ("joint_retry", "recover")
EPISODES = ("admissions", "restarts", "pauses", "resumes", "changes", "charge_s",
            "options", "selected", "credit_checks", "event_work_checks")
FLOW = ("starts", "completed", "grows", "resume_grows", "cards_added", "shrinks", "cards_removed",
        "growth_faster", "growth_no_gain", "growth_slower", "speed_recovered_on_growth",
        "speed_recovered_on_start", "gpu_rounds", "active_job_rounds")
FILTER = ("cpu_dominated", "filtered", "cpu_changes", *(
    prefix + field for prefix in ("filtered_", "changed_") for field in
    ("job_rounds", "live", "layout_kept", "contract_kept", "faster", "cpu_lift",
     "more_cards", "same_cards", "fewer_cards")))
SUMS = ("jobs", "admitted_jobs", "cards_recovered", "speed_recovered", *EPISODES, *FLOW, *FILTER)
PAIRED = ("grows", "cards_added", "growth_no_gain", "gpu_hours")


class Growth:
    def __init__(self):
        self.open = {}
        self.stats = Counter()

    def observe(self, event):
        kind = event["kind"]
        if kind not in ("active", "pause", "complete"):
            return
        t, j = event["round"], event["job"]
        old = self.open.pop(j, None)
        if old is not None:
            previous, cards = old
            require(t > previous and cards == event["before"]["cards"], "Broken allocation history")
            self.stats["gpu_rounds"] += (t - previous) * cards
            self.stats["active_job_rounds"] += t - previous
        if kind != "active":
            require(old is not None, "Pause or completion outside execution")
            self.stats["completed"] += int(kind == "complete")
            return
        before, after, actions = event["before"], event["after"], event["actions"]
        require((old is None) == ("start" in actions or "resume" in actions), "Unmatched active event")
        require((before is None) == ("start" in actions), "Incorrect start state")
        self.open[j] = t, after["cards"]
        self.stats["starts"] += int(before is None)
        if "speed_recovery" in actions:
            self.stats["speed_recovered_on_growth"] += int("grow" in actions)
            self.stats["speed_recovered_on_start"] += int("start" in actions)
        if before is None:
            return
        change = after["cards"] - before["cards"]
        require((change > 0) == ("grow" in actions) and (change < 0) == ("shrink" in actions),
                "Card transition disagrees with action")
        if change > 0:
            self.stats["grows"] += 1
            self.stats["resume_grows"] += int("resume" in actions)
            self.stats["cards_added"] += change
            gain = after["rate"] - before["rate"]
            self.stats["growth_faster" if gain > EPS else "growth_no_gain"] += 1
            self.stats["growth_slower"] += int(gain < -EPS)
        elif change < 0:
            self.stats["shrinks"] += 1
            self.stats["cards_removed"] -= change


def check_filter(state, candidates, prefix, model, jobs, nodes, stats):
    """Last relevant proposal per job in this round, as in Experiment.check."""
    if not candidates:
        return
    stats[prefix + "job_rounds"] += len(candidates)
    occupied = Counter()
    for item in state["running"]:
        for n, width, *_ in item["nodes"]:
            occupied[n] += width
    for item in state["running"]:
        job = item["job"]
        if job not in candidates:
            continue
        before = candidates[job]
        stats[prefix + "live"] += 1
        cards = sum(n[1] for n in item["nodes"])
        k = "more_cards" if cards > before["cards"] else "fewer_cards" if cards < before["cards"] else "same_cards"
        stats[prefix + k] += 1
        if layout(item) != layout(before):
            continue
        stats[prefix + "layout_kept"] += 1
        if not same_contract(item, before):
            continue
        stats[prefix + "contract_kept"] += 1
        actual, gpu = item["effective_samples_per_s"], item["gpu_samples_per_s"]
        require(isclose(actual, before["rate"], rel_tol=1e-10), "Kept contract changed rate")
        equal, ram_fixed = [], []
        for n, width, _, ram in item["nodes"]:
            cpu, memory = model.node_share(nodes[n][1], occupied[n], width)
            equal.append((n, width, cpu, memory))
            ram_fixed.append((n, width, cpu, ram))
        shared = min(gpu, model.limit(jobs[job], equal))
        only_cpu = min(gpu, model.limit(jobs[job], ram_fixed))
        stats[prefix + "faster"] += int(actual > shared + EPS)
        stats[prefix + "cpu_lift"] += int(actual > max(shared, only_cpu) + EPS)


def reconcile(rounds, trials, enabled, model, jobs, nodes, stats):
    """Compare every filtered trial and the winner-changing subset with final contracts."""
    trial = next(trials, None)
    for state in rounds:
        index = state["round"]
        filtered, changed = {}, {}
        while trial is not None and trial["round"] == index:
            cpu = trial["cpu"]
            stats["cpu_dominated"] += len(cpu)
            old = trial["unfiltered_pick"]
            differs = old != trial["selected"]
            if differs:
                require(enabled and any(x["index"] == old for x in cpu), "Winner changed without CPU filter")
                stats["cpu_changes"] += 1
            if enabled:
                for item in cpu:
                    stats["filtered"] += 1
                    filtered[item["job"]] = item["before"]
                    if differs and old == item["index"]:
                        changed[item["job"]] = item["before"]
            trial = next(trials, None)
        require(trial is None or trial["round"] > index, "Unordered trials")
        check_filter(state, filtered, "filtered_", model, jobs, nodes, stats)
        check_filter(state, changed, "changed_", model, jobs, nodes, stats)
        yield state
    require(trial is None, "Trial outside the replay")


def ratios(row):
    def percent(count, total, label=None):
        row[(label or count) + "_pct"] = 100 * row[count] / row[total] if row[total] else None
    percent("cards_recovered", "admitted_jobs", "cards_recovery")
    percent("speed_recovered", "admitted_jobs", "speed_recovery")
    percent("growth_no_gain", "grows")
    row["gpu_hours"] = row["gpu_rounds"] * INTERVAL / 3600


def collect(run, episodes, growth, filters):
    by_job = {r["job"]: r for r in episodes}
    require(not growth.open and len(episodes) == len(by_job) and by_job.keys() == run.jobs.keys(),
            "Unfinished or unmatched job ledger")
    m = run.manifest
    row = dict(run=run.name, cpu=m["cpu"], seed=m["seed"], policy=m["policy"], jobs=len(by_job))
    for j, r in by_job.items():
        require(int(r["queue_s"]) == run.jobs[j]["queue_s"] and int(r["jct_s"]) == run.jobs[j]["jct_s"],
                "Changed episode times")
    row.update({k: sum(int(r[k]) for r in episodes) for k in EPISODES})
    row.update({k: growth.stats[k] for k in FLOW})
    row.update({k: filters[k] for k in FILTER})
    require(row["starts"] == row["completed"] == row["jobs"] and
            row["gpu_rounds"] == sum(run.metrics["gpu_rounds_by_gpu"].values()) and
            row["active_job_rounds"] * INTERVAL == sum(int(r["run_s"]) for r in episodes) and
            all(row[k] == sum(int(r[k]) for r in episodes) for k in ("grows", "shrinks")),
            f"{run.name}: inconsistent committed allocation counts")
    direct = [r for r in episodes if int(r["admissions"])]
    row["admitted_jobs"] = len(direct)
    delays = {}
    for key in ("cards", "speed"):
        values = [int(r[key + "_recovery_s"]) for r in direct if r[key + "_recovery_s"] not in ("", None)]
        delays[key] = values
        row[key + "_recovered"] = len(values)
        row[key + "_median_s"] = median(values) if values else None
    ratios(row)
    return row, delays


def archived(root, names):
    ledgers = {name: Growth() for name in names}
    groups = defaultdict(list)
    with (root / "episodes.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["run"] in ledgers:
                groups[row["run"]].append(row)
    with gzip.open(root / "transitions.jsonl.gz", "rb") as stream:
        for event in map(loads, stream):
            if event["run"] in ledgers:
                ledgers[event["run"]].observe(event)
    previous = {r["run"]: r for r in read_json(root / "audit.json")["runs"]}
    for name in names:
        folder = root / "runs" / name
        audit = previous[name]
        for file in ("jobs.json", "metrics.json", "run.json"):
            require(audit["artifact_sha256"][file] == digest(folder / file), "Changed control")
        run = load_run(folder)
        row, delays = collect(run, groups[name], ledgers[name], Counter())
        require(row["gpu_rounds"] == audit["scopes"]["all"]["gpu_rounds"], "Control GPU ledger mismatch")
        yield row, delays


def inspect(args):
    path, arena = args
    run = load_run(path)
    m = run.manifest
    require(m["policy"] in NEW and m["catalog_sha256"] == digest(CATALOG), "Unexpected replay or model")
    model = HostModel(read_json(CATALOG), "share", m["cpu"], m["ram"], m["input_map"])
    telemetry = read_json(path / "telemetry.json")["counts"]
    filters, growth = Counter(), Growth()
    with gzip.open(path / "rounds.jsonl.gz", "rb") as raw, gzip.open(path / "events.jsonl.gz", "rb") as events, \
            gzip.open(path / "trials.jsonl.gz", "rb") as trials, (path / "admissions.jsonl").open("rb") as admissions:
        rounds = reconcile(map(loads, raw), map(loads, trials), m["policy"] in CPU_FIRST, model, run.jobs,
                           topology(arena / SPEC), filters)
        jobs = follow(run, model, rounds, map(loads, admissions), map(loads, events), growth.observe)
    row, delays = collect(run, jobs, growth, filters)
    for k in ("cpu_dominated", "filtered", "cpu_changes", "filtered_live",
              "filtered_contract_kept", "filtered_faster"):
        require(row[k] == telemetry.get(k, 0), f"{run.name}: inconsistent {k}")
    require(row["credit_checks"] == row["options"] == telemetry.get("option", 0), "Unverified option")
    print(run.name, row["jobs"], "jobs reconciled", flush=True)
    return row, delays


def summarize(records):
    refs = {(x["cpu"], x["seed"]): x for x, _ in records if x["policy"] == "recover"}
    groups = defaultdict(list)
    for row, delays in records:
        groups[row["cpu"], row["policy"]].append((row, delays))
        ref = refs[row["cpu"], row["seed"]]
        for k in PAIRED:
            row[k + "_saved_vs_recover"] = ref[k] - row[k]
    for (cpu, policy), group in sorted(groups.items()):
        seeds = sorted(r["seed"] for r, _ in group)
        require(len(set(seeds)) == len(group), "Duplicate seed")
        out = dict(cpu=cpu, policy=policy, runs=len(group), seeds="|".join(map(str, seeds)))
        out.update({k: sum(r[k] for r, _ in group) for k in SUMS})
        ratios(out)
        for k in PAIRED:
            out["mean_" + k] = fmean(r[k] for r, _ in group)
            key = k + "_saved_vs_recover"
            out["mean_" + key] = fmean(r[key] for r, _ in group)
            out[k + "_wins_vs_recover"] = sum(r[key] > 0 for r, _ in group)
        for k in ("cards", "speed"):
            delays = [v for _, values in group for v in values[k]]
            out[k + "_median_s"] = median(delays) if delays else None
        yield out


def analyze(chosen, out, archive, workers=6, arena=ARENA):
    require(workers > 0, "Positive workers required")
    names, tasks, refs = [], [], {}
    for c, s, p in chosen.cells():
        if p not in ARCHIVED + NEW:
            continue
        name = dirname(c, s, p)
        path = (archive if p in ARCHIVED else out) / "runs" / name
        run = load_run(path)
        require((run.manifest["cpu"], run.manifest["seed"], run.manifest["policy"]) == (c, s, p),
                "Wrong replay identity")
        require((run.manifest["skip_rounds"], run.manifest["rounds"]) == WINDOWS[chosen.stage],
                "Wrong replay window")
        check_pair(refs.setdefault((c, s), run), run)
        if p in ARCHIVED:
            names.append(name)
        else:
            tasks.append((path, arena))
    records = list(archived(archive, names))
    if workers == 1:
        records.extend(map(inspect, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            records.extend(pool.map(inspect, tasks))
    summary = list(summarize(records))
    rows = [r for r, _ in records]
    ledger = out / "audit.json"
    audit_digest = None
    if ledger.exists():
        audit = {x["run"]: x for x in read_json(ledger)["runs"]}
        audit_digest = digest(ledger)
        for r in rows:
            require(audit[r["run"]]["scopes"]["all"]["gpu_rounds"] == r["gpu_rounds"] and
                    audit[r["run"]]["active_job_rounds"] == r["active_job_rounds"], "Different execution audit")
    write_csv(out / "realized.csv", rows)
    write_csv(out / "summary_realized.csv", summary)
    report = dict(stage=chosen.stage, cells=len(rows), controls=len(names), new_cells=len(tasks),
                  jobs=sum(r["jobs"] for r in rows), groups=summary,
                  new_credit_checks=sum(r["credit_checks"] for r in rows if r["policy"] in NEW),
                  new_event_work_checks=sum(r["event_work_checks"] for r in rows if r["policy"] in NEW),
                  archive={k: digest(archive / k) for k in ("episodes.csv", "transitions.jsonl.gz", "audit.json")},
                  audit_sha256=audit_digest,
                  method="Growth compares consecutive committed allocations, including resumes but excluding starts. "
                         "Cards added sum positive differences. GPU hours integrate actual occupancy, including "
                         "reconfiguration. No gain compares effective speeds before tuning deductions. "
                         "Counts sum over labels. Recovery is conditional on a job's first admission per seed, "
                         "and delays on reaching the threshold. Control checks come from Task 3.4 ledgers. "
                         "Savings use matched Recover minus observed per seed.",
                  filters="Only CPU-first arms actively filter. Filtered and changed counts ending in job_rounds "
                          "deduplicate the last filtered proposal and last removed winner per job and round. "
                          "Layout includes GPU type and per-node widths. Contract adds CPU and RAM. CPU lift requires "
                          "the same contract and final speed above both equal sharing and shared CPU with actual "
                          "RAM. These same-round counts are observations, not causal estimates.")
    write_json(out / "realized.json", report)
    print("Checked", len(rows), "runs including", len(names), "archived controls")
    return report


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--arena", type=Path, default=ARENA)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    analyze(*arguments(args), args.workers, args.arena)
