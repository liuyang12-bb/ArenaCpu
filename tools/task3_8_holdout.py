"""Prepare disjoint Task 3.8 holdouts and replay only the frozen Task 3.7 controls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import redirect_stdout
import csv
from functools import partial
import io
import os
from pathlib import Path
import subprocess
import sys

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
import task3_7_audit as audit37
import task3_7_matrix as old
from task3_7_matrix import ARENA, CAPACITY, Cell, CLOCK, JOBS, POLICIES, SOURCE, SPEC, TRACE, folder, inputs

BASE = ROOT / "results/task3_8/holdout"
SEEDS = tuple(range(3801, 3809))
OFFSET, END = 3328, 4608
MIXES = (90, 30)
CELLS = tuple(Cell(m, 3, 6, False, seed, p) for seed in SEEDS for m in MIXES for p in POLICIES)


def windows(arena):
    def rows(name):
        return audit37.primary.source_rows(arena / "traces" / name)

    old_ids = {r["job_id"] for name in (*audit37.primary.TRACES.values(), SOURCE) for r in rows(name)}
    early = [r for r in rows(CLOCK) if int(r["submission_time"]) < 1945572 and r["num_gpu"] in ("1", "2", "4")]
    old_ids.update(r["job_id"] for r in early[:OFFSET])
    sample = early[OFFSET:END]
    keys = {r["job_id"] for r in sample}
    require(len(early) == 7231 and OFFSET == old.OFFSET + old.JOBS * len(old.SEEDS) and
            END - OFFSET == len(keys) == JOBS * len(SEEDS) and keys.isdisjoint(old_ids), "Source overlap")
    times = [int(r["submission_time"]) for r in early[OFFSET-1:END]]
    require(times == sorted(times) and all(int(r["duration"]) > 0 for r in sample), "Invalid arrivals")
    for i, seed in enumerate(SEEDS):
        yield seed, sample[i*JOBS:(i+1)*JOBS]


def build(base, arena, create=False):
    parent = old.verify(old.BASE, arena)
    meta, rates = audit37.primary.load_rates(arena, audit37.primary.ORACLE)
    require(meta == parent["oracle"], "GPU oracle drift")
    original = arena / "resources" / SPEC
    widths = dict(old.topology(original).values())
    full, = read_json(original)
    spec = [{k: dict(x, node_num=x["node_num"]//10) for k, x in full.items()}]
    index = {}
    for i, (seed, block) in enumerate(windows(arena)):
        for mix in MIXES:
            cell = Cell(mix, 3, 6, False, seed, "share")
            dest = inputs(base, cell)
            jobs, labels, length, total, fallback = old.generate(block, seed, mix, 3, widths, rates)
            blobs = {TRACE: old.as_csv(jobs), SPEC: old.encoded(spec), "labels.json": old.encoded(labels)}
            info = dict(scenario=cell.scenario, mix=mix, load=3, seed=seed, jobs=len(jobs), rounds=length,
                        cost_gpu_ms=total, realized_load=total/(CAPACITY*300000*length), reference_fallback=fallback,
                        tick_first=int(block[0]["submission_time"]), tick_last=int(block[-1]["submission_time"]),
                        source_begin=OFFSET+i*JOBS, source_end_exclusive=OFFSET+(i+1)*JOBS,
                        raw_sha256=old.fingerprint(old.as_csv(block)), trace_sha256=old.fingerprint(blobs[TRACE]),
                        topology_sha256=old.fingerprint(blobs[SPEC]), labels_sha256=old.fingerprint(blobs["labels.json"]),
                        cards=dict(Counter(str(r["num_gpu"]) for r in jobs)),
                        models=dict(Counter(r["model_name"] for r in jobs)), templates=dict(Counter(labels.values())))
            blobs["meta.json"] = old.encoded(info)
            index[dest.name] = info
            if create:
                dest.mkdir(parents=True, exist_ok=False)
                for name, data in blobs.items():
                    (dest/name).write_bytes(data)
            require(all((dest/name).read_bytes() == data for name, data in blobs.items()), f"Input drift: {dest}")
    require({p.name for p in (base/"inputs").iterdir()} == set(index), "Unexpected input folder")
    inherited = {k: parent[k] for k in ("versions", "oracle", "task37_sha256", "matrix37_sha256",
                                          "source_sha256", "inherited_matrix_sha256")}
    return dict(**inherited, seeds=list(SEEDS), cells=len(CELLS), policies=list(POLICIES), mixes=list(MIXES),
                settings=[[3, 6, False]], capacity=CAPACITY, source_begin=OFFSET, source_end_exclusive=END,
                previous_freeze_sha256=digest(old.BASE/"freeze.json"), holdout_sha256=digest(Path(__file__)),
                inputs=index)


def verify(base=BASE, arena=ARENA):
    plan = read_json(base/"freeze.json")
    require(plan == build(base, arena), "Changed control design or source files")
    return plan


def prepare(base=BASE, arena=ARENA):
    require(not any((base/name).exists() for name in ("freeze.json", "inputs", "runs")), "Use a fresh base")
    write_json(base/"freeze.json", build(base, arena, True))
    return verify(base, arena)


def launch(base, arena, workers, resume):
    verify(base, arena)
    sha = digest(base/"freeze.json")
    queue = []
    for i, cell in enumerate(CELLS):
        path = folder(base, cell)
        if path.exists():
            require(resume and (path/"schedule.json").is_file() and
                    read_json(path/"run.json")["freeze_sha256"] == sha, f"Partial or existing run: {path}")
        else:
            queue.append(i)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")

    def one(i):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "one", "--base", str(base),
               "--arena", str(arena), "--index", str(i), "--sha", sha]
        # Preserve raw output in the usual control files without displaying holdout metrics.
        subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, check=True)
        print("Completed", folder(base, CELLS[i]).name, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, queue))
    verify(base, arena)


def check_inputs(base, arena, meta, freeze, rates, plan):
    """Recompute row contents with the separate fractional-arithmetic implementation."""
    sources = {}
    for seed, block in windows(arena):
        for mix in MIXES:
            dest = inputs(base, Cell(mix, 3, 6, False, seed, "share"))
            nodes = audit37.check_topology(arena/"resources"/SPEC, dest/SPEC)
            raw, labels, length = audit37.derive(block, seed, mix, 3, nodes, rates)
            with (dest/TRACE).open(encoding="utf-8-sig", newline="") as f:
                table = csv.DictReader(f, strict=True)
                require(table.fieldnames == list(raw[0]) and list(table) == raw, "Invalid synthetic jobs")
            require(read_json(dest/"labels.json") == labels, "Invalid labels")
            fields = dict(trace_sha256=digest(dest/TRACE), topology_sha256=digest(dest/SPEC),
                          labels_sha256=digest(dest/"labels.json"), rounds=length)
            require(all(plan["inputs"][dest.name][k] == v for k, v in fields.items()), "Changed metadata")
            expected = dict(fields, freeze_sha256=freeze, original_trace_sha256=meta["trace_hashes"]["philly"],
                            original_topology_sha256=meta["topology_sha256"])
            sources[mix, 3, seed] = raw, nodes, labels, expected
    return sources


def validate(item, **kwargs):
    with redirect_stdout(io.StringIO()):
        return audit37.validate(item, **kwargs)


def audit(base=BASE, arena=ARENA, workers=3, fresh=False):
    plan = verify(base, arena)
    sha = digest(base/"freeze.json")
    meta, rates = audit37.primary.load_rates(arena, audit37.primary.ORACLE)
    sources = check_inputs(base, arena, meta, sha, rates, plan)
    groups, items = {}, []
    paths = {folder(base, c): c for c in CELLS}
    require(len(paths) == 32 and set(paths) == {p for p in (base/"runs").iterdir() if p.is_dir()},
            "Missing or extra control runs")
    for path, cell in paths.items():
        raw, nodes, labels, expected = sources[cell.mix, cell.load, cell.seed]
        run = audit37.load_run(path)
        audit37.check_manifest(run, cell, expected)
        audit37.check_jobs(run, raw, nodes, labels, rates)
        audit37.check_pair(run, groups.setdefault(cell[:-1], run))
        items.append((path, run, nodes, False))
    require(len(groups) == len(sources) == 16, "Missing control pairs")
    auditors = {name: audit37.code(name) for name in (*audit37.AUDIT_MODULES, "task3_8_holdout")}
    check = partial(validate, cache=base/"ledger_cache", rates=rates, fresh=fresh,
                    oracle_hash=meta["gpu_rates_sha256"], auditors=auditors)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(check, items))
    require({r["run"] for r in rows} == {p.name for p in paths}, "Missing ledger")
    result = {k: sum(r[k] for r in rows) for k in audit37.TOTALS}
    result.update(cells=len(rows), groups=len(groups), complete_matrix=True, complete_groups=True,
                  capped_cells=0, capped_violations=0, cluster_gpus=CAPACITY, runs=rows, freeze_sha256=sha,
                  gpu_rates_sha256=meta["gpu_rates_sha256"], auditor_sha256=auditors["task3_8_holdout"])
    write_json(base/"audit.json", result)
    print("Verified", len(rows), "control ledgers and", len(groups), "matched pairs")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "run", "audit", "one"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sha", help=argparse.SUPPRESS)
    args = parser.parse_args()
    base, arena = args.base.resolve(), args.arena.resolve()
    if args.action == "one":
        import task3_7_run
        require(args.index in range(len(CELLS)) and digest(Path(__file__)) ==
                read_json(base/"freeze.json")["holdout_sha256"], "Unexpected worker or implementation")
        task3_7_run.replay(base, arena, CELLS[args.index], args.sha)
    elif args.action == "run":
        launch(base, arena, args.workers, args.resume)
    elif args.action == "audit":
        audit(base, arena, args.workers, args.fresh)
    else:
        plan = (prepare if args.action == "prepare" else verify)(base, arena)
        print(len(plan["inputs"]), "inputs,", plan["cells"], "controls,", digest(base/"freeze.json"))


if __name__ == "__main__":
    main()
