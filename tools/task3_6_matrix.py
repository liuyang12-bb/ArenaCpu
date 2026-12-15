"""Deterministic, disjoint small-job replays with an input-only load calibration."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
import io
import json
from math import ceil
from pathlib import Path
from typing import NamedTuple

from task2_8_prepare import ROOT, digest, read_json, require_checkout, write_json
from task2_9_analyze import topology
from task3_2_audit import ARENA
import task3_3_audit as prior
import task3_5_run as frozen

BASE = ROOT / "results/task3_6"
TRACE = "simulate_trace_philly.csv"  # native reader's filename, only in the derived folder
SPEC = "sim_cluster_spec.json"
JOBS, CAPACITY, SCALE = 256, 320, 8
SEEDS = tuple(range(3601, 3609))
LOADS = dict(high=3, stress=6, light=0.5)
SCENARIOS = tuple(LOADS)
CPUS = (6, 3)
POLICIES = ("share", "joint_retry", "recover", "preview")
CLOCK = "simulate_trace_row.csv"
SOURCE = "dummy_trace.csv"
CUTOFF = 1945572
PROTOCOL = ROOT / "docs/task3_6_protocol.md"


class Cell(NamedTuple):
    scenario: str
    cpu: int
    seed: int
    policy: str


CELLS = tuple(Cell(s, c, i, p) for s in SCENARIOS for i in SEEDS for c in CPUS for p in POLICIES)


def inputs(base, cell):
    return base / "inputs" / f"{cell.scenario}_s{cell.seed}"


def folder(base, cell):
    return base / "runs" / f"{cell.scenario}_c{cell.cpu}_s{cell.seed}_{cell.policy}"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def pool(arena):
    def rows(name):
        return prior.source_rows(arena / "traces" / name)
    excluded = {r["job_id"] for name in prior.TRACES.values() for r in rows(name)}
    small = {"1", "2", "4"}
    jobs = [r for r in rows(SOURCE) if r["num_gpu"] in small and r["job_id"] not in excluded]
    ticks = [r for r in rows(CLOCK) if r["num_gpu"] in small and int(r["submission_time"]) < CUTOFF]
    check((len(jobs), len(ticks)) == (2227, 7231), "Unexpected source populations")
    ids = set(excluded)
    n = JOBS * len(SEEDS)
    for block in (jobs[:n], ticks[:n]):
        times = [int(r["submission_time"]) for r in block]
        check(times == sorted(times), "Time inversion")
        keys = {r["job_id"] for r in block}
        check(len(keys) == n and ids.isdisjoint(keys), "Reused source identity")
        ids.update(keys)
    return jobs[:n], ticks[:n]


def request(row, widths, rates):
    gpu = row["gpu_type"]
    count = int(row["num_gpu"])
    width = min(widths[gpu], count)
    nodes = count // width
    rate, exact = rates[prior.model(row)][f"{nodes}_{gpu}_{nodes}_n_{width}_d"]
    ms = round(int(row["batch_size"]) * 1000 / rate)
    work = int(row["num_iteration"]) // SCALE // 5
    check(work > 0 and ms > 0 and nodes * width == count, "Invalid work or layout")
    return ms * work * count, exact


def transform(jobs, ticks, length):
    """Preserve order, positive scaled work and the template deadline slack."""
    start, end = ticks[0], ticks[-1]
    check(end > start and length > 0 and ticks == sorted(ticks), "Empty or reversed time interval")
    span = end - start
    for r, t in zip(jobs, ticks, strict=True):
        stamp = start + ((t-start) * length * 300 + span - 1) // span
        iterations = int(r["num_iteration"]) // SCALE
        check(iterations >= 5, "Empty scaled job")
        slack = Decimal(r["deadline"]) - int(r["submission_time"])
        yield dict(r, submission_time=str(stamp), deadline=str(slack + stamp), num_iteration=str(iterations))


def as_csv(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def build(base, arena, create):
    oracle, rates = prior.load_rates(arena, prior.ORACLE)
    require_checkout(arena, oracle["arena_commit"])
    versions = frozen.versions()
    check(versions == read_json(frozen.BASE / "dev/freeze.json")["versions"], "Task 3.5 has changed")
    source = arena / "resources" / SPEC
    full, = read_json(source)
    widths = dict(topology(source).values())
    check(all(c["node_num"] % 4 == 0 for c in full.values()), "Fractional nodes")
    spec = [{g: dict(c, node_num=c["node_num"]//4) for g, c in full.items()}]
    check(sum(widths[g]*c["node_num"] for g, c in spec[0].items()) == CAPACITY, "Wrong capacity")
    spec_bytes = (json.dumps(spec, indent=2) + "\n").encode()
    jobs, clock = pool(arena)
    index = {}
    for i, seed in enumerate(SEEDS):
        part = slice(i * JOBS, (i+1) * JOBS)
        block = jobs[part]
        ticks = [int(r["submission_time"]) for r in clock[part]]
        costs = [request(r, widths, rates) for r in block]
        total = sum(x for x, _ in costs)
        for scenario, target in LOADS.items():
            directory = inputs(base, Cell(scenario, 6, seed, "share"))
            length = max(1, ceil(Fraction(total, CAPACITY * 300000) / Fraction(target)))
            rows = list(transform(block, ticks, length))
            trace = as_csv(rows)
            meta = dict(scenario=scenario, seed=seed, jobs=len(block), rounds=length,
                        target_load=target, cost_gpu_ms=total, load=total/(CAPACITY*300000*length),
                        reference_fallback=sum(not exact for _, exact in costs),
                        trace_sha256=fingerprint(trace), topology_sha256=fingerprint(spec_bytes),
                        source_begin=part.start, source_end_exclusive=part.stop,
                        tick_first=ticks[0], tick_last=ticks[-1],
                        tick_ids_sha256=fingerprint(as_csv(clock[part])),
                        original_jobs_sha256=fingerprint(as_csv(block)),
                        cards=dict(Counter(r["num_gpu"] for r in block)),
                        models=dict(Counter(r["model_name"] for r in block)),
                        gpus=dict(Counter(r["gpu_type"] for r in block)))
            index[directory.name] = meta
            if create:
                directory.mkdir(exist_ok=False, parents=True)
                (directory / TRACE).write_bytes(trace)
                (directory / SPEC).write_bytes(spec_bytes)
                write_json(directory / "meta.json", meta)
            check(read_json(directory / "meta.json") == meta and
                  (directory / TRACE).read_bytes() == trace and (directory / SPEC).read_bytes() == spec_bytes,
                  f"Derived inputs differ at {directory}")
    return dict(primary=dict(scenario="high", cpu=6, policy="preview", control="share",
                             metric="100 * (1 - sum(JCT_policy) / sum(JCT_control))", strict_goal_pct=20),
                oracle=oracle, versions=versions, cells=len(CELLS), policies=list(POLICIES),
                cpus=list(CPUS), seeds=list(SEEDS), targets=LOADS, capacity=CAPACITY,
                input_iteration_divisor=SCALE, native_iteration_divisor=5,
                source_sha256={key: digest(arena/"traces"/key) for key in (SOURCE, CLOCK)},
                protocol_sha256=digest(PROTOCOL), matrix36_sha256=digest(Path(__file__)),
                task36_sha256=digest(Path(__file__).with_name("task3_6_run.py")), inputs=index)


def verify(base=BASE, arena=ARENA):
    saved = read_json(base / "freeze.json")
    check(saved == build(base, arena, False), "Frozen inputs, protocol or code changed")
    return saved


def prepare(base=BASE, arena=ARENA):
    check(not any((base/k).exists() for k in ("freeze.json", "inputs", "runs")), "Use a fresh --base")
    data = build(base, arena, True)
    write_json(base / "freeze.json", data)
    return verify(base, arena)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = (verify if args.verify else prepare)(args.base.resolve(), args.arena.resolve())
    print(len(result["inputs"]), "inputs,", result["cells"], "cells,", digest(args.base / "freeze.json"))
