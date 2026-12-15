"""Verify Task 3.5 Philly replays and reuse only intact, audited Task 3.4 controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
import gzip
from itertools import product
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_analysis import check_pair, load_run
from task3_1_audit import audit_rows, require
from task3_2_audit import ARENA, HostAudit, SPEC
from task3_2_validate import code, hashes
import task3_3_audit as primary
from task3_3_load import write_csv
from task3_3_small_audit import audit_rejections
import task3_4_audit as prior

BASE = ROOT / "results/task3_5"
ARCHIVE = ROOT / "results/task3_4"
CONTROLS = ("share", "joint_retry", "recover")
NEW = ("preview", "protect", "cpu_first", "combined", "fixed_ram")
POLICIES = CONTROLS + NEW
WINDOWS = {"dev": (0, 1440), "main": (2000, 3716)}
PINS = {"task34": "task3_4_run", "intervention": "task3_4_policy"}
NEW_PINS = {"task35": "task3_5_run", "preview35": "task3_5_preview", "policy35": "task3_5_policy"}
AUDITORS = ("task3_5_audit", "task3_4_audit", "task3_3_audit", "task3_3_small_audit", "task3_2_audit",
            "task3_2_validate", "task3_1_audit", "task3_1_analysis")


def grid(stage):
    return ((6,), (2901,)) if stage == "dev" else ((3, 6), tuple(range(3301, 3306)))


def subset(values, domain):
    if values is None:
        return domain
    require(len(values) == len(set(values)) and values and set(values) <= set(domain),
            f"Invalid or duplicate selection {values} for {domain}")
    return tuple(x for x in domain if x in values)


@dataclass(frozen=True)
class Selection:
    stage: str
    cpus: tuple
    seeds: tuple
    policies: tuple

    @property
    def full(self):
        return (self.cpus, self.seeds) == grid(self.stage) and self.policies == POLICIES

    def cells(self):
        return product(self.cpus, self.seeds, self.policies)

    def describe(self):
        return dict(stage=self.stage, cpus=list(self.cpus), seeds=list(self.seeds),
                    policies=list(self.policies), complete_matrix=self.full)


def selection(stage, cpu=None, seed=None, policy=None):
    require(stage in WINDOWS, "Unknown stage")
    cpus, seeds = grid(stage)
    return Selection(stage, subset(cpu, cpus), subset(seed, seeds), CONTROLS + subset(policy, NEW))


def dirname(cpu, seed, policy):
    return f"philly_c{cpu}_s{seed}_{policy}"


def paths_for(out, archive, chosen):
    paths = {}
    for cpu, seed, policy in chosen.cells():
        name = dirname(cpu, seed, policy)
        root = archive if policy in CONTROLS else out
        path = root / "runs" / name
        require((path / "run.json").is_file(), f"Missing required replay {path}")
        paths[name] = path
    if chosen.full:
        present = {p.name for p in (out / "runs").iterdir() if p.is_dir()}
        require(present == {dirname(c, s, p) for c, s, p in chosen.cells() if p in NEW},
                "Unexpected additional replay in full matrix")
    return paths


def check_groups(runs, chosen):
    """Check entire cross-product, including completely absent CPU/seed pairs."""
    expected = set(chosen.cells())
    refs, seen = {}, set()
    for run in runs:
        m = run.manifest
        cpu, seed, p = m["cpu"], m["seed"], m["policy"]
        key = (cpu, seed, p)
        require(key in expected and key not in seen and run.name == dirname(*key), f"Unexpected replay {run.name}")
        require((m["skip_rounds"], m["rounds"]) == WINDOWS[chosen.stage], "Incorrect replay window")
        check_pair(run, refs.setdefault((cpu, seed), run))
        seen.add(key)
    require(expected == seen, f"Missing cells {sorted(expected - seen)}")
    return [dict(cpu=cpu, seed=seed, present=list(chosen.policies),
                 missing=sorted(set(POLICIES) - set(chosen.policies))) for cpu, seed in sorted(refs)]


def view(run, policy):
    return replace(run, manifest=dict(run.manifest, policy=policy))


def check_manifest(run, meta):
    """Validate the true name first, then apply the previous common executor checks."""
    m = run.manifest
    name = m["policy"]
    require(name in POLICIES and run.name == dirname(m["cpu"], m["seed"], name), "Wrong policy or run name")
    require(m.get("shadow") is False, f"{run.name}: uninstrumented shadow")
    pins = {**PINS, **NEW_PINS} if name in NEW else PINS
    for key, module in pins.items():
        require(m.get(key + "_sha256") == code(module), f"{run.name}: changed {module}")
    if name in NEW:
        require(m.get("move_ram") is (name != "fixed_ram"), "Inconsistent host RAM intervention")
        model = replace(view(run, "recover"), name=dirname(m["cpu"], m["seed"], "recover"))
        return prior.check_manifest(model, meta)
    require("task35_sha256" not in m, "Task 3.5 cell cannot act as an archived control")
    return prior.check_manifest(run, meta)


def payload(path, policy):
    """Capture every execution artifact from the previous audit plus new trial data."""
    retry = policy != "share"
    require((path / "admissions.jsonl").is_file() == retry, f"{path.name}: wrong retry artifacts")
    values = hashes(path, retry)
    values["rejections.json"] = digest(path / "rejections.json")
    if policy in NEW:
        for file in ("trials.jsonl.gz", "telemetry.json", "timing.jsonl.gz"):
            values[file] = digest(path / file)
    if retry:
        values["events.jsonl.gz"] = digest(path / "events.jsonl.gz")
    return values


def archived_rows(archive, meta):
    previous = read_json(archive / "audit.json")
    decisions = read_json(archive / "decision_audit.json")
    require(previous["complete_groups"] and not previous["budget_violations"]
            and not previous["rate_mismatches"], "Incomplete or invalid Task 3.4 audit")
    require(decisions["auditor_sha256"] == code("task3_4_decisions")
            and decisions["gpu_rates_sha256"] == meta["gpu_rates_sha256"], "Stale Task 3.4 decision audit")
    records = {r["run"]: r for r in previous["runs"]}
    require(len(records) == previous["cells"] == len(previous["runs"]) == decisions["cells"],
            "Duplicate or missing Task 3.4 audit records")
    return records, decisions["artifact_sha256"]


def reuse(run, row, decisions, files, meta):
    """No new control is fabricated or simulated. Match hashes from both prior audits."""
    m = run.manifest
    require(m["policy"] in CONTROLS and row["run"] == run.name
            and (row["cpu"], row["seed"], row["policy"]) == (m["cpu"], m["seed"], m["policy"])
            and row["jobs"] == len(run.jobs) and row["rounds"] == run.metrics["rounds"]
            and row["invalid_candidates"] == m["invalid_candidates"] and row["swap_exceptions"] == run.guards
            and not row["budget_violations"] and not row["rate_mismatches"], "Wrong archived control")
    require(row["auditor_sha256"] == code("task3_4_audit")
            and row["primary_auditor_sha256"] == code("task3_3_audit")
            and row["guard_auditor_sha256"] == code("task3_3_small_audit")
            and row["gpu_rates_sha256"] == meta["gpu_rates_sha256"], "Stale control audit")
    expected = dict(row["artifact_sha256"])
    expected["rejections.json"] = row["rejection_log_sha256"]
    for key, sha in decisions.items():
        require(key not in expected or expected[key] == sha, "Contradictory prior hashes")
        expected[key] = sha
    require(files == expected, f"{run.name}: mismatched Task 3.4 control files")
    return dict(row, source="task3_4", artifact_sha256=files)


def verify_execution(path, run, meta, rates, arena):
    """Replay the host ledger. Keep CPU-only memory checks separate from GPU/retry checks."""
    m = run.manifest
    swaps = read_json(path / "swap_events.json")
    require(len(swaps) == run.guards and all(e["unchanged"] and e["line"] == 835 for e in swaps),
            "Unverified swap exception")
    guard = audit_rejections(path, run, rates)
    nodes = topology(arena / SPEC)
    primary.check_inputs(run, primary.source_rows(arena / "traces" / m["trace_filename"]), nodes, rates)
    actions = primary.actions(path, view(run, "joint_retry"))
    mode = "cpu_only" if m["policy"] == "fixed_ram" else "joint_retry"
    host = HostAudit(view(run, mode), nodes, read_json(CATALOG), rates)
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        ledger = audit_rows(run, host.verify(map(prior.loads, stream)))
    scopes = host.summary()
    require(scopes["all"]["job_rounds"] == ledger["active_job_rounds"] and
            scopes["all"]["gpu_rounds"] == sum(ledger["gpu_rounds"].values()), "Incomplete ledger")
    if mode == "cpu_only":
        require(scopes["all"]["ram_changed_job_rounds"] == 0, "Unexpected cache transfer")
    return dict(run=run.name, **ledger, **guard, scopes=scopes, policy=m["policy"],
                cpu=m["cpu"], ram=m["ram"], seed=m["seed"], trace_type=m["trace_type"],
                skip_rounds=m["skip_rounds"], submission_rounds=m["rounds"], origin_s=run.origin,
                trace_sha256=m["trace_sha256"], topology_sha256=m["topology_sha256"],
                gpu_rates_sha256=meta["gpu_rates_sha256"], stderr_bytes=(path / "stderr.log").stat().st_size,
                swap_exceptions=run.guards, budget_violations=0, rate_mismatches=0, actions=actions,
                source="task3_5", auditor_sha256=code("task3_5_audit"))


def validate(path, cache, arena, oracle, fresh=False):
    meta, rates = primary.load_rates(arena, oracle)
    run = load_run(path)
    require(check_manifest(run, meta) and run.manifest["policy"] in NEW, "Wrong intervention")
    files = payload(path, run.manifest["policy"])
    sources = {n: code(n) for n in AUDITORS}
    dest = cache / (path.name + ".json")
    if dest.is_file() and not fresh:
        row = read_json(dest)
        if (row["run"] == run.name and row["artifact_sha256"] == files and row["auditors"] == sources
                and row["gpu_rates_sha256"] == meta["gpu_rates_sha256"]):
            print("Cached", path.name, flush=True)
            return row
    row = verify_execution(path, run, meta, rates, arena)
    row.update(artifact_sha256=files, auditors=sources)
    write_json(dest, row)
    print("Verified", run.name, row["rounds"], "rounds", flush=True)
    return row


def audit(chosen, out, archive, workers=1, arena=ARENA, oracle=primary.ORACLE, fresh=False, cache_only=False):
    require(workers > 0, "Expected positive workers")
    paths = paths_for(out, archive, chosen)
    runs = [load_run(p) for p in paths.values()]
    coverage = check_groups(runs, chosen)
    meta, _ = primary.load_rates(arena, oracle)
    previous, decisions = archived_rows(archive, meta)
    rows, pending = [], []
    for run in runs:
        p = run.manifest["policy"]
        path = paths[run.name]
        if p in CONTROLS:
            check_manifest(run, meta)
            rows.append(reuse(run, previous[run.name], decisions[run.name], payload(path, p), meta))
        else:
            pending.append(path)
    check = partial(validate, cache=out / "ledger_cache", arena=arena, oracle=oracle, fresh=fresh)
    if workers == 1:
        new = list(map(check, pending))
    else:
        with ProcessPoolExecutor(max_workers=min(len(pending), workers)) as pool:
            new = list(pool.map(check, pending))
    rows.extend(new)
    require({r["run"] for r in rows} == set(paths), "Missing ledger")
    total = lambda items: {k: sum(r[k] for r in items) for k in prior.TOTALS}
    result = dict(**total(rows), new=total(new), cells=len(rows), new_cells=len(new),
                  controls=len(rows)-len(new), groups=len(coverage), coverage=coverage,
                  selection=chosen.describe(), complete_groups=all(not g["missing"] for g in coverage),
                  complete_matrix=chosen.full, archived_audit_sha256=digest(archive / "audit.json"),
                  archived_decisions_sha256=digest(archive / "decision_audit.json"), runs=rows,
                  scope="Execution, host contracts, original actions and guard. Counts include reused controls. "
                        "New trial predictions are checked separately.")
    if not cache_only:
        write_json(out / "audit.json", result)
        write_csv(out / "audit.csv", [dict(source=r["source"], **prior.flat(r)) for r in rows])
    print("Checked", len(new), "new runs and", len(rows) - len(new), "reused controls")
    return result


def parser(doc):
    cli = argparse.ArgumentParser(description=doc)
    cli.add_argument("--stage", choices=tuple(WINDOWS), required=True)
    cli.add_argument("--out", type=Path, help="Stage directory containing runs/")
    cli.add_argument("--archive", type=Path, help="Task 3.4 stage directory")
    cli.add_argument("--cpu", type=int, nargs="+")
    cli.add_argument("--seed", type=int, nargs="+")
    cli.add_argument("--policy", choices=NEW, nargs="+", help="Subset of interventions. All three controls are required.")
    return cli


def arguments(args):
    return (selection(args.stage, args.cpu, args.seed, args.policy),
            args.out or BASE / args.stage, args.archive or ARCHIVE / args.stage)


def main():
    cli = parser(__doc__)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--arena", type=Path, default=ARENA)
    cli.add_argument("--oracle", type=Path, default=primary.ORACLE)
    cli.add_argument("--fresh", action="store_true", help="Recheck every selected intervention from raw rounds")
    cli.add_argument("--cache-only", action="store_true", help="Validate a subset without publishing a partial audit")
    args = cli.parse_args()
    audit(*arguments(args), args.workers, args.arena, args.oracle, args.fresh, args.cache_only)


if __name__ == "__main__":
    main()
