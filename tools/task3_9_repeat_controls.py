"""Recheck instrumented Arena-Share against the archived 3.8 Share jobs and round streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task3_2_validate import code
from task3_7_matrix import ARENA, CAPACITY, Cell, JOBS, SPEC, TRACE, folder, inputs
import task3_8_holdout as prior
from task3_8_holdout import MIXES, SEEDS, OFFSET, END, check_inputs, windows
import task3_9_holdout as original

BASE = ROOT / "results/task3_9/recheck/holdout"
POLICIES = ("share",)
CELLS = tuple(Cell(m, 3, 6, False, seed, "share") for seed in SEEDS for m in MIXES)
INPUT_FILES = (TRACE, SPEC, "labels.json", "meta.json")
OUTPUT_FILES = ("jobs.json", "rounds.jsonl.gz")


def build(base, arena, create=False):
    plan = prior.verify(prior.BASE, arena)
    frozen, audit_path = prior.BASE/"freeze.json", prior.BASE/"audit.json"
    archive = read_json(audit_path)
    require(archive["freeze_sha256"] == digest(frozen) and archive["complete_matrix"] and
            archive["complete_groups"] and not archive["budget_violations"] and not archive["rate_mismatches"]
            and archive["auditor_sha256"] == code("task3_8_holdout"), "Stale or invalid archived controls")
    files = {r["run"]: r["artifact_sha256"] for r in archive["runs"]}
    require(len(files) == len(archive["runs"]) == len(prior.CELLS) and
            set(files) == {folder(prior.BASE, c).name for c in prior.CELLS}, "Incomplete archive")
    controls = {}
    for cell in CELLS:
        src, dest = inputs(prior.BASE, cell), inputs(base, cell)
        path = folder(prior.BASE, cell)
        controls[path.name] = {k: digest(path/k) for k in OUTPUT_FILES}
        require(all(files[path.name][k] == v for k, v in controls[path.name].items()), "Changed archived outputs")
        if create:
            dest.mkdir(parents=True, exist_ok=False)
            for name in INPUT_FILES:
                (dest/name).write_bytes((src/name).read_bytes())
        require({p.name for p in dest.iterdir()} == set(INPUT_FILES) and
                all((dest/k).read_bytes() == (src/k).read_bytes() for k in INPUT_FILES), "Changed replay input")
    require({p.name for p in (base/"inputs").iterdir()} == set(plan["inputs"]), "Unexpected replay inputs")
    plan.update(cells=len(CELLS), policies=list(POLICIES), controls=controls,
                holdout38_freeze_sha256=digest(frozen), holdout38_audit_sha256=digest(audit_path),
                holdout38_sha256=plan["holdout_sha256"], holdout39_sha256=code("task3_9_holdout"),
                trace39_sha256=code("task3_9_trace"), holdout_sha256=digest(Path(__file__)),
                scope="Recheck of Task 3.8 holdout controls, not new windows.")
    return plan


def verify(base=BASE, arena=ARENA):
    saved = read_json(base/"freeze.json")
    require(saved == build(base, arena), "Changed repeat design, inputs or frozen code")
    return saved


def prepare(base=BASE, arena=ARENA):
    require(not any((base/k).exists() for k in ("freeze.json", "inputs", "runs")), "Use a fresh base")
    base.mkdir(parents=True, exist_ok=True)
    if not (base/".gitignore").exists():
        (base/".gitignore").write_bytes(b"/inputs/\n/runs/\n/ledger_cache/\n")
    write_json(base/"freeze.json", build(base, arena, True))
    return verify(base, arena)


def one(base, arena, index, sha):
    require(index in range(len(CELLS)) and sha == digest(base/"freeze.json"), "Bad index or freeze")
    plan = read_json(base/"freeze.json")
    require(plan["trace39_sha256"] == code("task3_9_trace") and
            plan["holdout_sha256"] == digest(Path(__file__)), "Changed control implementation")
    import task3_7_run
    import task3_9_trace
    cell = CELLS[index]
    with task3_9_trace.capture(folder(base, cell)):
        task3_7_run.replay(base, arena, cell, sha)


def launch(base, arena, workers, resume):
    verify(base, arena)
    sha = digest(base/"freeze.json")
    queue = []
    for i, c in enumerate(CELLS):
        path = folder(base, c)
        if not path.exists():
            queue.append(i)
        else:
            require(resume and (path/"schedule.json").is_file() and (path/original.SLOTS).is_file() and
                    read_json(path/"run.json")["freeze_sha256"] == sha, "Partial or existing control")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")

    def replay(index):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "one", "--base", str(base), "--arena",
               str(arena), "--index", str(index), "--sha", sha]
        subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, check=True)
        print("Completed", folder(base, CELLS[index]).name, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(replay, queue))
    verify(base, arena)


def rounds_digest(path):
    """Read to EOF and exclude the nondeterministic gzip header timestamp."""
    sha = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            sha.update(block)
    return sha.hexdigest()


def compare(base, result):
    comparisons = {}
    for r in result["runs"]:
        old, new = (root/"runs"/r["run"] for root in (prior.BASE, base))
        detail = {}
        for key, name, checksum in (("jobs", OUTPUT_FILES[0], digest), ("rounds", OUTPUT_FILES[1], rounds_digest)):
            before, after = checksum(old/name), checksum(new/name)
            detail[key] = dict(original_sha256=before, repeat_sha256=after, identical=before == after)
        comparisons[r["run"]] = detail
    mismatches = [name for name, detail in comparisons.items() if not all(v["identical"] for v in detail.values())]
    return dict(cells=len(comparisons), mismatches=mismatches, identical=not mismatches, comparisons=comparisons,
                method="SHA-256 of jobs.json and decompressed rounds.jsonl bytes. Timing and gzip headers excluded.")


def audit(base=BASE, arena=ARENA, workers=4, fresh=False):
    # Reuse every execution and slot-file check before persisting the comparison.
    with patch.multiple(original, CELLS=CELLS, verify=verify, check_inputs=check_inputs), \
            patch.object(original, "write_json") as output:
        result = original.audit(base, arena, workers, fresh)
        output.assert_called_once_with(base/"audit.json", result)
    result.update(ledger_auditor_sha256=result["auditor_sha256"], auditor_sha256=digest(Path(__file__)),
                  repeat=compare(base, result))
    write_json(base/"audit.json", result)
    print("Mismatches versus archived jobs or decompressed rounds:", result["repeat"]["mismatches"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "audit", "one"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sha", help=argparse.SUPPRESS)
    args = parser.parse_args()
    base, arena = args.base.resolve(), args.arena.resolve()
    if args.action == "one":
        one(base, arena, args.index, args.sha)
    elif args.action == "run":
        launch(base, arena, args.workers, args.resume)
    elif args.action == "audit":
        audit(base, arena, args.workers, args.fresh)
    else:
        plan = (prepare if args.action == "prepare" else verify)(base, arena)
        print(len(plan["inputs"]), "inputs,", plan["cells"], "controls,", digest(base/"freeze.json"))


if __name__ == "__main__":
    main()
