"""Post hoc Staged billing sensitivity only. No native Arena migration or admission limits.

python -B tools/task3_9_cost_probe.py run --workers 2
python -B tools/task3_9_cost_probe.py verify
For a fresh rerun alongside archived results, pass --out with the same new
directory to both commands. The 3.9 Free and Share ledgers must be available.
The optimizer, including its old cost estimate, is frozen. Only the realized
charge predicate changes. Synthetic slot IDs maximize retention per job/node.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from math import ceil
import os
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_simulate import CATALOG, HostModel
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_3_load import write_csv
import task3_8_audit as audit
import task3_8_run as replay
from task3_8_validation import Staged
import task3_9_matrix as m
from task3_9_slots import verify_slots


SEEDS = tuple(range(3901, 3909))
GPU = audit.primary.ORACLE / "gpu_rates.json"
ARMS = ("share", "free", "retained")
FILES = ("jobs.json", "metrics.json", "run.json", "rounds.jsonl.gz")


def place(previous, layout):
    """Reserve intersections first, then fill vacancies by alias and slot index."""
    needs = defaultdict(Counter)
    for j, (_, count, locations, _, _) in layout.items():
        q, rest = divmod(count, len(locations))
        require(q and not rest and len(set(locations)) == len(locations)
                and set(locations) <= previous.keys(), "Invalid requested nodes")
        for node in locations:
            needs[node][j] = q
    assigned, charged = {}, set()
    for node, old in previous.items():
        left = needs[node]
        new = [""] * len(old)
        for index, j in enumerate(old):
            if j and left[j] > 0:
                new[index] = j
                left[j] -= 1
        free = [i for i, j in enumerate(new) if not j]
        require(sum(left.values()) <= len(free), "Slot overflow")
        for i, j in zip(free, sorted(left.elements())):
            new[i] = j
            charged.add(j)
        assigned[node] = new
    return assigned, charged


class Meter:
    def __init__(self, planner, nodes):
        self.planner = planner
        self.table = {n: [""]*width for n, (_, width) in nodes.items()}
        self.charged = set()

    def plan(self, active, previous, step):
        layout = self.planner.plan(active, previous, step)
        self.table, self.charged = place(self.table, layout)
        return layout

    def simulate(self, host, records, rates, origin, emit):
        serve = replay.serve

        def bill(job, layout, old, clock, host, rates):
            # The frozen serve() uses its old argument exclusively for the charge flag.
            prior = None if job["job"] in self.charged else layout
            return serve(job, layout, prior, clock, host, rates)

        def log(row):
            emit(dict(row, slots=self.table))
            self.charged = set()  # no new slots in the subsequent silent intervals

        with patch.object(replay, "serve", bill):
            return replay.simulate(self, host, records, rates, origin, log)


def context(seed,base):
    design = read_json(base/"freeze.json")
    require(tuple(design["seeds"]) == SEEDS and seed in SEEDS, "Wrong windows")
    for name, sha in design["modules"].items():
        require(digest(Path(__file__).with_name(name+".py")) == sha, "Changed source "+name)
    require(digest(CATALOG) == design["oracle"]["catalog_sha256"] and
            digest(GPU) == design["oracle"]["gpu_rates_sha256"], "Profile drift")
    cell = m.Cell(90, 3, 6, seed, "retained")
    src = m.source(base, cell)
    meta = design["inputs"][src.name]
    pins = {}
    for k, name in (("trace", m.hold.TRACE), ("topology", m.hold.SPEC), ("labels", "labels.json")):
        key = k+"_sha256"
        pins[key] = digest(src/name)
        require(pins[key] == meta[key], "Input drift "+name)
    return src, topology(src/m.hold.SPEC), dict(**cell._asdict(), **pins, rounds=meta["rounds"],
            freeze_sha256=digest(base/"freeze.json"), ram=62.5, supply=1.1, post_hoc=True)


def launch(seed, output, base):
    from task3_8_plan import Planner
    src, nodes, manifest = context(seed,base)
    rates, catalog = read_json(GPU), read_json(CATALOG)
    origin, records = replay.workload(src, rates, nodes)
    planner = Staged(Planner, nodes, rates, catalog, 6, True)
    meter = Meter(planner, nodes)
    dest = output / str(seed)
    dest.mkdir(parents=True, exist_ok=False)
    with gzip.open(dest/"rounds.jsonl.gz", "wt", encoding="utf8", compresslevel=3) as stream:
        def emit(row):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
        metrics = meter.simulate(HostModel(catalog, "share", 6, 62.5, "cards"), records, rates, origin, emit)
    manifest.update(origin=origin, planner_stats=dict(planner.stats))
    write_json(dest/"run.json", manifest)
    write_json(dest/"jobs.json", records)
    write_json(dest/"metrics.json", metrics)
    return seed



def check_slots(old, current, layouts):
    """Independently check the assignment and infer charging from width increases."""
    require(old.keys() == current.keys(), "Changed hardware")
    charged = set()
    for n, prev in old.items():
        new = current[n]
        target = Counter({j: dict(loc)[n] for j, (_, loc) in layouts.items() if n in dict(loc)})
        require(len(new) == len(prev) and Counter(filter(bool, new)) == target, "Slot occupancy")
        delta = target - Counter(prev)
        charged.update(delta)
        extras = []
        for i, j in enumerate(prev):
            if j and prev[:i+1].count(j) <= target[j]:
                require(new[i] == j, "Lost retained slot")
            else:
                extras.append(new[i])
        require(extras == sorted(delta.elements()) + [""]*(len(extras)-sum(delta.values())),
                "Nondeterministic fill")
    return charged


def ledger(rows, jobs, origin, nodes, rates, catalog):
    remaining = {j: float(r["input_iter"]) for j, r in jobs.items()}
    old = {n: [""]*k for n, (_, k) in nodes.items()}
    changes, waits, evidence, first, ended = Counter(), Counter(), Counter(), {}, {}
    released, last, charged, waived, count = False, {}, 0, 0, 0
    for t, row in enumerate(rows):
        count += 1
        require(row["round"] == t and row["interval_start_s"] == origin+300*t and len(ended) < len(jobs), "Clock")
        current, service = audit.resources(row["running"], jobs, nodes, rates, catalog, 6, "staged")
        active = {j for j, r in jobs.items() if r["arrive_round"] <= t and j not in ended}
        wait = set(row["pending"])
        require(wait == active-current.keys() and len(wait) == len(row["pending"])
                and current.keys() <= active and (current or not active), "Active set")
        layouts = {e["job"]: e["nodes"] for e in row["running"]}
        require(released or any(j["arrive_round"] == t for j in jobs.values()) or last == layouts,
                "Quiet-round reallocation")
        last, released = layouts, False
        charge = check_slots(old, row["slots"], current)
        waits.update(wait)
        for e in row["running"]:
            j = e["job"]
            first.setdefault(j, t)
            require(e["changed"] is (j in charge), "Incorrect slot bill")
            audit.check_value(e["remaining_iterations"], remaining[j], "remaining")
            n = sum(k for _, k in current[j][1])
            seconds = min(40, 10*n) if j in charge else 0
            if not seconds and sum(v.count(j) for v in old.values()) > n:
                waived += 1
            charged += seconds
            changes[j] += j in charge
            evidence[e["evidence"]] += n
            remaining[j] -= service[j]/jobs[j]["batch"]*(300-seconds)
            if remaining[j] < 1e-7:
                ended[j], released = t+1, True
        old = row["slots"]
    require(ended.keys() == jobs.keys(), "Unfinished")
    for j, job in jobs.items():
        require(job["changes"] == changes[j] and job["remaining_iterations"] == job["debt_s"] == 0
                and job["queue_s"] == waits[j]*300 and job["start_time_s"] == origin+first[j]*300
                and job["completion_time_s"] == origin+ended[j]*300
                and job["jct_s"] == 300*(ended[j]-job["arrive_round"]), "Job ledger mismatch")
    return dict(rounds=count, changes=sum(changes.values()), charge_s=charged,
                gpu_rounds_by_lookup=dict(evidence), waived_shrinks=waived)


def read_rows(path):
    with gzip.open(path/"rounds.jsonl.gz", "rb") as stream:
        yield from map(json.loads, stream)


def first_split(free, retained):
    """Until the first billing difference, even node quotas and work must agree."""
    for a, b in zip(free, retained, strict=True):
        def physical(r):
            return r["round"], r["pending"], [dict(e, changed=None) for e in r["running"]]
        require(physical(a) == physical(b), "Diverged before any bill differed")
        if [e["changed"] for e in a["running"]] != [e["changed"] for e in b["running"]]:
            return a["round"]
    return -1


def compare(seed, groups):
    result = dict(seed=seed)
    for arm, records in groups.items():
        jct = sorted(r["jct_s"] for r in records)
        n = len(jct)
        result[arm+"_mean_jct_s"] = sum(jct)/n
        result[arm+"_p95_jct_s"] = jct[ceil(.95*n)-1]
        result[arm+"_mean_queue_s"] = sum(r["queue_s"] for r in records)/n
        result[arm+"_charges"] = sum(r["changes"] for r in records)
    for arm, ref in (("retained","free"), ("retained","share"), ("free","share")):
        for key in ("mean_jct_s", "p95_jct_s", "mean_queue_s"):
            v = result[ref+"_"+key]
            result[f"{arm}_vs_{ref}_{key}_reduction_pct"] = 100*(1-result[arm+"_"+key]/v) if v else None
    return result



def verify(output,base):
    rates, catalog = read_json(GPU), read_json(CATALOG)
    pooled = {k: [] for k in ARMS}
    details, windows = {}, []
    controls = read_json(base/"holdout"/"audit.json")
    require(controls["complete_matrix"] and controls["freeze_sha256"] == digest(base/"holdout"/"freeze.json"),
            "Stale Share audit")
    for seed in SEEDS:
        src, nodes, expected = context(seed,base)
        paths = {arm: m.folder(base, m.Cell(90, 3, 6, seed, arm)) for arm in ("free", "share")}
        paths["retained"] = output/str(seed)
        hashes = {k: {name: digest(path/name) for name in FILES} for k, path in paths.items()}
        share = paths["share"]
        pin, = [r["artifact_sha256"] for r in controls["runs"] if r["run"] == share.name]
        hashes["share"]["slots.jsonl.gz"] = digest(share/"slots.jsonl.gz")
        require(all(pin[k] == v for k, v in hashes["share"].items()), "Changed Share files")
        slots = verify_slots(share, nodes)
        ref = load_run(share)
        groups = {"share": list(ref.jobs.values())}
        charges = dict(share=slots["slot_charge_s"])
        for arm in ("free", "retained"):
            path = paths[arm]
            run = load_run(path)
            audit.same_inputs(list(run.jobs.values()), ref.jobs)
            audit.check_run(run.manifest, m.Cell(90,3,6,seed,arm), ref, expected["freeze_sha256"])
            args = (read_rows(path), run.jobs, ref.origin, nodes, rates, catalog)
            totals = ledger(*args) if arm == "retained" else audit.ledger(*args, 6, "staged")
            audit.check_metrics(run.metrics, run.jobs, totals)
            groups[arm] = list(run.jobs.values())
            charges[arm] = totals["charge_s"]
        require(len(ref.jobs) == 160 and all(run.manifest[k] == v for k,v in expected.items()),
                "Changed probe conditions")
        for arm in ARMS:
            pooled[arm].extend(groups[arm])
        windows.append(dict(compare(seed, groups), **{k+"_charge_s": v for k,v in charges.items()}))
        details[str(seed)] = dict(charges_s=charges, files=hashes, waived_shrinks=totals["waived_shrinks"],
                    first_different_bill_round=first_split(read_rows(paths["free"]),read_rows(paths["retained"])))
    summary = compare("pooled", pooled)
    for arm in ARMS:
        summary[arm+"_charge_s"] = sum(w[arm+"_charge_s"] for w in windows)
    info = dict(post_hoc=True, eligible_for_primary=False, native_search_constraints=False,
                design="Staged complete replan. Retain per-job per-node lowest overlapping slot IDs, "
                       "fill by sorted alias. Bill once for any acquired slot. Frozen planner estimate.",
                paired_windows=8, jobs_per_arm=1280, script_sha256=digest(Path(__file__)),
                undefined_reductions="A zero baseline has no percentage reduction. CSV cell left blank.",
                freeze_sha256=digest(base/"freeze.json"), summary=summary, windows=details)
    write_csv(output/"windows.csv", windows)
    write_json(output/"summary.json", info)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run","verify"))
    parser.add_argument("--workers", type=int, default=2, choices=(1,2))
    parser.add_argument("--base", type=Path, default=m.BASE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.base = args.base.resolve()
    args.out = args.out or args.base/"cost_probe"
    if args.action == "run":
        require(not args.out.exists() or not any(args.out.iterdir()), "Use a fresh output directory")
        for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for seed in pool.map(launch, SEEDS, [args.out]*len(SEEDS), [args.base]*len(SEEDS)):
                print("Completed", seed, flush=True)
    else:
        verify(args.out,args.base)
