"""Hold out eight 160-job windows and block the GPU request mix independently of work."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from random import Random
from typing import NamedTuple

from task2_8_prepare import ROOT, digest, read_json, write_json, require_checkout
from task2_9_analyze import topology
import task3_3_audit as prior
import task3_5_run as frozen
from task3_6_matrix import ARENA, CLOCK, SOURCE, SPEC, TRACE, as_csv, check, fingerprint

BASE = ROOT/"results/task3_7"
PROTOCOL = ROOT/"docs/task3_7_protocol.md"
JOBS, CAPACITY, OFFSET = 160, 128, 2048
SEEDS = tuple(range(3701, 3709))
MIXES = (30, 50, 70, 90)
FOURS = {30: 48, 50: 32, 70: 16, 90: 8}
SETTINGS = ((3, 6, False), (6, 6, False), (3, 3, False), (3, 6, True))
POLICIES = ("share", "preview")
TYPES = (("moe__690M", 256, "a100"), ("moe__690M", 256, "a40"),
         ("moe__690M", 256, "v100"), ("moe__690M", 256, "a10"),
         ("bert__760M", 128, "a100"), ("bert__760M", 128, "a40"),
         ("wide_resnet__500M", 256, "v100"), ("wide_resnet__500M", 256, "a40"))
LABELS = ("low_sensitivity",)*4 + ("cpu_sensitive",)*2 + ("cpu_cache_sensitive",)*2


class Cell(NamedTuple):
    mix: int
    load: int
    cpu: int
    capped: bool
    seed: int
    policy: str

    @property
    def scenario(self):
        return f"m{self.mix}_l{self.load}"


# Interleave the matched growth controls. The primary comparison is scheduled first.
CELLS = tuple(Cell(m, load, cpu, capped, seed, p)
              for conditions in ((SETTINGS[0], SETTINGS[3]), (SETTINGS[1],), (SETTINGS[2],))
              for m in reversed(MIXES) for seed in SEEDS for load, cpu, capped in conditions for p in POLICIES)


def inputs(base, cell):
    return base/"inputs"/f"{cell.scenario}_s{cell.seed}"


def folder(base, cell):
    mode = "cap" if cell.capped else "free"
    return base/"runs"/f"{cell.scenario}_c{cell.cpu}_{mode}_s{cell.seed}_{cell.policy}"


def pool(arena):
    def rows(name):
        return prior.source_rows(arena/"traces"/name)
    old = {r["job_id"] for f in (*prior.TRACES.values(), SOURCE) for r in rows(f)}
    early = [r for r in rows(CLOCK) if int(r["submission_time"]) < 1945572 and r["num_gpu"] in ("1", "2", "4")]
    old.update(r["job_id"] for r in early[:OFFSET])
    sample = early[OFFSET:OFFSET+JOBS*len(SEEDS)]
    ids = {r["job_id"] for r in sample}
    ticks = [int(r["submission_time"]) for r in sample]
    check(len(early) == 7231 and len(ids) == JOBS*len(SEEDS) and ids.isdisjoint(old), "Source overlap")
    check(ticks == sorted(ticks) and all(int(r["duration"]) > 0 for r in sample), "Invalid clocks")
    return sample


def design(seed):
    rng = Random(seed)
    order = list(range(JOBS))
    rng.shuffle(order)
    result = {}
    for start in range(0, JOBS, 8):
        specs, labels = list(TYPES), list(LABELS)
        rng.shuffle(specs)
        rng.shuffle(labels)
        for rank, (spec, label) in enumerate(zip(specs, labels, strict=True), start):
            result[order[rank]] = rank, spec, label
    return result


def cards(rank, mix):
    if rank < JOBS*mix//100:
        return 1
    return 4 if rank >= JOBS-FOURS[mix] else 2


def period(rates, widths, model, batch, gpu, size):
    width = min(size, widths[gpu])
    n = size//width
    rate, exact = rates[model.replace("__", "_")+f"_{batch}"][f"{n}_{gpu}_{n}_n_{width}_d"]
    ms = round(1000*batch/rate)
    check(ms > 0 and width*n == size, "Unsupported configuration")
    return ms, exact


def generate(block, seed, mix, load, widths, rates):
    plan = design(seed)
    jobs, labels = [], {}
    total = fallback = 0
    for i, row in enumerate(block):
        rank, (model, batch, gpu), label = plan[i]
        count = cards(rank, mix)
        single, exact = period(rates, widths, model, batch, gpu, 1)
        check(exact, "Single-card calibration must be exact")
        work = (1000*int(row["duration"]) + single//2)//single
        check(work > 0, "Empty work")
        ms, exact = period(rates, widths, model, batch, gpu, count)
        total += ms*count*work
        fallback += int(not exact)
        labels[row["job_id"]] = label
        jobs.append(dict(job_id=row["job_id"], submission_time=row["submission_time"], num_iteration=5*work,
                         model_name=model, deadline=row["deadline"], batch_size=batch, num_gpu=count, gpu_type=gpu))
    den = CAPACITY * 300000 * load
    length = (total+den-1)//den
    start = int(block[0]["submission_time"])
    span = int(block[-1]["submission_time"])-start
    check(span > 0 and length > 0, "Missing submission range")
    for job in jobs:
        old = int(job["submission_time"])
        stamp = start + ((old-start)*length*300+span-1)//span
        job.update(submission_time=stamp, deadline=str(Decimal(job["deadline"])+stamp-old))
    return jobs, labels, length, total, fallback


def encoded(data):
    return (json.dumps(data, indent=2, ensure_ascii=False)+"\n").encode()


def build(base, arena, create):
    oracle, rates = prior.load_rates(arena, prior.ORACLE)
    require_checkout(arena, oracle["arena_commit"])
    versions = frozen.versions()
    check(versions == read_json(frozen.BASE/"dev/freeze.json")["versions"], "Policy drift")
    original = arena/"resources"/SPEC
    widths = dict(topology(original).values())
    full, = read_json(original)
    check(all(x["node_num"] % 10 == 0 for x in full.values()), "Nonintegral topology")
    spec = [{k: dict(x, node_num=x["node_num"]//10) for k, x in full.items()}]
    check(sum(widths[k]*x["node_num"] for k, x in spec[0].items()) == CAPACITY, "Invalid capacity")
    sample = pool(arena)
    index = {}
    for i, seed in enumerate(SEEDS):
        block = sample[i*JOBS:(i+1)*JOBS]
        for mix in MIXES:
            for load in (3, 6):
                cell = Cell(mix, load, 6, False, seed, "share")
                dest = inputs(base, cell)
                jobs, labels, length, total, fallback = generate(block, seed, mix, load, widths, rates)
                blobs = {TRACE: as_csv(jobs), SPEC: encoded(spec), "labels.json": encoded(labels)}
                meta = dict(scenario=cell.scenario, mix=mix, load=load, seed=seed, jobs=len(jobs), rounds=length,
                            cost_gpu_ms=total, realized_load=total/(CAPACITY*300000*length), reference_fallback=fallback,
                            tick_first=int(block[0]["submission_time"]), tick_last=int(block[-1]["submission_time"]),
                            source_begin=OFFSET+i*JOBS, source_end_exclusive=OFFSET+(i+1)*JOBS,
                            raw_sha256=fingerprint(as_csv(block)), trace_sha256=fingerprint(blobs[TRACE]),
                            topology_sha256=fingerprint(blobs[SPEC]), labels_sha256=fingerprint(blobs["labels.json"]),
                            cards=dict(Counter(str(r["num_gpu"]) for r in jobs)),
                            models=dict(Counter(r["model_name"] for r in jobs)), templates=dict(Counter(labels.values())))
                blobs["meta.json"] = encoded(meta)
                index[dest.name] = meta
                if create:
                    dest.mkdir(parents=True, exist_ok=False)
                    for name, data in blobs.items():
                        (dest/name).write_bytes(data)
                check(all((dest/name).read_bytes() == data for name, data in blobs.items()), f"Input drift: {dest}")
    return dict(primary=dict(mix=90, load=3, cpu=6, capped=False, policy="preview", control="share", strict_goal_pct=20),
                oracle=oracle, versions=versions, cells=len(CELLS), policies=list(POLICIES), seeds=list(SEEDS),
                mixes=list(MIXES), settings=[list(s) for s in SETTINGS], capacity=CAPACITY,
                source_sha256={name: digest(arena/"traces"/name) for name in (CLOCK, SOURCE)},
                protocol_sha256=digest(PROTOCOL), matrix37_sha256=digest(Path(__file__)),
                inherited_matrix_sha256=digest(Path(__file__).with_name("task3_6_matrix.py")),
                task37_sha256=digest(Path(__file__).with_name("task3_7_run.py")), inputs=index)


def verify(base=BASE, arena=ARENA):
    saved = read_json(base/"freeze.json")
    check(saved == build(base, arena, False), "Frozen protocol, code or input drift")
    return saved


def prepare(base=BASE, arena=ARENA):
    check(not any((base/k).exists() for k in ("freeze.json", "inputs", "runs")), "Use a fresh --base")
    write_json(base/"freeze.json", build(base, arena, True))
    return verify(base, arena)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = (verify if a.verify else prepare)(a.base.resolve(), a.arena.resolve())
    print(len(result["inputs"]), "inputs,", result["cells"], "cells,", digest(a.base/"freeze.json"))
