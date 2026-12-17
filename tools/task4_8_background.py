"""Replay the existing S4 policy, on the 4.7 holdout windows, in an isolated directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import partial
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task3_3_load import write_csv
from task4_5_run import environment
import task4_7_matrix as m
import task4_7_run as runner
import task4_7_audit as review

BASE = ROOT / "results/task4_8/background"
PROTOCOL = ROOT / "docs/task4_8_protocol.md"


def cells():
    return tuple(m.Cell("holdout", g, s, n, "S4") for n in m.HOLDOUT_SEEDS
                 for s in m.SCENARIOS for g in ("B", "D"))


def design(base, arena, create=False):
    origin = m.BASE / "freeze.json"
    prev = read_json(origin)
    v = read_json(m.BASE / "verification.json")
    require(v["verified"] and v["freeze_sha256"] == digest(origin)
            and prev["modules"] == m.code(prev["modules"]), "Changed 4.7 sources")
    inputs, levels = m.fresh.prepare(base / "holdout", arena, create)
    for key, records in [("inputs", inputs), ("levels", levels)]:
        require(all(prev[key][k] == rec for k, rec in records.items()), key)
    require(len(cells()) == len(set(cells())) == 48 and len(inputs) == 8 and len(levels) == 24,
            "Incomplete experiment")
    inherited = {k: prev[k] for k in ("periods", "oracle", "official", "jobs", "versions",
                                      "task37_sha256", "matrix37_sha256")}
    return dict(**inherited, stage="task4_8_S4_background", parent_sha256=digest(origin),
                protocol_sha256=digest(PROTOCOL), cells=len(cells()), inputs=inputs, levels=levels,
                policies={"S4": m.settings("S4")}, cell_keys=[list(c) for c in cells()],
                modules=prev["modules"] | m.code(("task4_8_background",)))


def launch(base, arena, sha, i):
    path = m.folder(base, cells()[i])
    if path.exists():
        require(read_json(path / "complete.json") == dict(freeze_sha256=sha,
                run_sha256=digest(path / "run.json")), "Stale run")
        return
    log = base / "logs" / (path.name + ".log")
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "cell", "--arena", str(arena),
           "--base", str(base), "--sha", sha, "--index", str(i)]
    with log.open("ab") as f:
        if subprocess.run(cmd, env=environment(), stdout=f, stderr=subprocess.STDOUT).returncode:
            raise RuntimeError(log.read_bytes()[-1600:].decode(errors="replace"))
    print("Done", path.name, read_json(path/"run.json")["wall_seconds"], flush=True)


def audit(base, arena, plan, workers):
    files = {m.folder(base,c) for c in cells()}
    require(files == set((base / "runs").iterdir()), "Expected exactly 48 run folders")
    tables = review.prior.verified_rates(arena)
    context = dict(freeze_sha256=digest(base/"freeze.json"), auditors=m.code(review.MODULES),
                   catalog_sha256=digest(review.prior.actions.CATALOG),
                   rates_sha256=digest(review.prior.actions.ORACLE/"gpu_rates.json"))
    one = partial(review.checked, base=base, plan=plan, context=context, tables=tables, resume=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(one, cells()))
    rows = [r for r, pins in checked]
    require(all(r["jobs"] == 320 and r["active_cpu"] and r["host_aware"]
                and not r["active_cache"] and not r["ram_changed_job_rounds"] for r in rows),
            "Unexpected CPU/cache switches")
    for n in m.HOLDOUT_SEEDS:
        batch = [r for r in rows if r["seed"] == n]
        require(len(batch) == 6 and len({r["paired_sha256"] for r in batch}) == 1,
                "Not paired on tasks")
    require(design(base, arena) == plan, "Source changed during audit")
    write_csv(base/"audit.csv", rows)
    result = dict(**context, complete_matrix=True, files={r["run"]: p for r,p in checked},
                  csv_sha256=digest(base/"audit.csv"), **review.aggregate(rows))
    write_json(base/"audit.json", result)
    print("S4 audit", result["runs"], "replays", result["jobs"], "jobs", result["rounds"], "rounds")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("start", "resume", "cell", "audit", "verify"))
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--arena", type=Path, default=m.ARENA)
    p.add_argument("--index", type=int)
    p.add_argument("--sha")
    p.add_argument("--workers", type=int, default=8, choices=range(1,17))
    args = p.parse_args()
    base, arena = args.base.resolve(), args.arena.resolve()
    if args.action == "cell":
        # Extend only the admissible experiment matrix for this child, no scheduler changes.
        with patch.object(m, "cells", cells):
            runner.one(base, arena, cells()[args.index], args.sha)
        return
    if args.action == "start":
        base.mkdir(parents=True, exist_ok=True)
        require(not any(base.iterdir()), "Use a new location, or resume")
        (base / ".gitignore").write_bytes(b"/runs/\n/logs/\n/ledger_cache/\n/progress/\n")
        plan = design(base, arena, True)
        write_json(base / "freeze.json", plan)
    plan = read_json(base / "freeze.json")
    require(plan == design(base, arena), "Stale freeze")
    sha = digest(base / "freeze.json")
    for name in ("runs","logs","ledger_cache"):
        (base/name).mkdir(exist_ok=True)
    if args.action in ("start", "resume"):
        print("S4 holdout", len(cells()), "runs", sha, flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(partial(launch, base, arena, sha), range(len(cells()))))
    if args.action == "verify":
        print("Verified inputs", sha)
    else:
        audit(base, arena, plan, min(6, args.workers))


if __name__ == "__main__":
    main()
