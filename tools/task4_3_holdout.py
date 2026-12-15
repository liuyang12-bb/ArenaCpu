"""Frozen empirical-duration workloads and instrumented Arena-Share controls for Task 4.3."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from fractions import Fraction
from functools import partial
from math import ceil
import os
from pathlib import Path
from random import Random
import subprocess
import sys

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_audit import require
import task3_6_matrix as source36
import task3_7_audit as audit37
import task3_7_matrix as legacy
from task3_7_matrix import (ARENA, CAPACITY, Cell, CLOCK, SPEC, TRACE, as_csv, encoded,
                           fingerprint, folder, inputs)
from task3_8_holdout import validate
from task3_9_holdout import SLOTS, slot_digest
from task3_9_slots import verify_slots


BASE = ROOT/"results/task4_3/holdout"
SHORT = BASE.parent/"short/holdout"
PROTOCOL = ROOT/"docs/task4_3_sources.md"
SEEDS, SHORT_SEEDS = tuple(range(4601, 4609)), tuple(range(4701, 4704))
JOBS, SHORT_JOBS, BLOCK = 320, 160, 160
MIXES, POLICIES = (30,), ("share",)
SCALE, LOAD_MS = 10**9, 3*CAPACITY*300000
ORIGIN = 300  # Arena scheduler.submit_job treats a zero timestamp as a request for wall time.


def cells(seeds):
    return tuple(Cell(30,3,6,False,s,"share") for s in seeds)


CELLS, SHORT_CELLS = cells(SEEDS), cells(SHORT_SEEDS)


def settings(base):
    return (SHORT_SEEDS, SHORT_JOBS) if base.resolve().parent.name == "short" else (SEEDS, JOBS)


def calibration(arena):
    """Fit one marginal distribution. Check unused official identities without sampling from them."""
    raw = audit37.primary.source_rows(arena/"traces"/CLOCK)
    small = [r for r in raw if int(r["num_gpu"]) in (1,2,4)]
    durations = sorted(int(r["duration"]) for r in small)
    require(len(raw) == 13047 and len(durations) == 13037 and
            (durations[0], durations[-1]) == (600,1573360), "Changed duration calibration")
    templates, _ = source36.pool(arena)
    used = {r["job_id"] for name in audit37.primary.TRACES.values()
            for r in audit37.primary.source_rows(arena/"traces"/name)}
    used.update(r["job_id"] for r in templates)
    used.update([r["job_id"] for r in small if int(r["submission_time"]) < source36.CUTOFF][:7168])
    used.update([r["job_id"] for r in small if int(r["submission_time"]) >= source36.CUTOFF
                 and r["job_id"] not in used][:1760])
    unused = [r for r in raw if r["job_id"] not in used]
    histogram = Counter(r["num_gpu"] for r in unused)
    require(len({r["job_id"] for r in unused}) == len(unused) == 133 and histogram == {"1":127,"2":1,"32":5},
            "Unexpected source availability")
    require(not any(j.startswith("syn43-") for j in used.union(r["job_id"] for r in raw)), "Synthetic ID collision")
    return durations, dict(file=CLOCK, source_sha256=digest(arena/"traces"/CLOCK), rows=len(raw),
                           calibration_rows=len(small), duration_sha256=fingerprint(encoded(durations)),
                           minimum_s=durations[0], maximum_s=durations[-1], unused_ids=len(unused),
                           unused_cards=dict(histogram), generator="Random(430000 + seed), integer quantile interpolation",
                           synthetic=True, independent_real_trace=False)


def interpolate(values, k):
    require(len(values) >= 2 and 0 <= k < SCALE, "Bad quantile")
    i, rem = divmod(k*(len(values)-1), SCALE)
    return values[i] + ((values[i+1]-values[i])*rem + SCALE//2)//SCALE


def clock(index, n, length):
    require(n in (JOBS, SHORT_JOBS) and 0 <= index < n and length > 0, "Invalid clock")
    pos, den = (index,n-1) if n == JOBS else (index//40,3)
    return (pos*length*300 + den-1)//den


def generate(seed, n, values, widths, rates):
    rng = Random(430000+seed)
    source = []
    for i in range(n):
        seconds = interpolate(values, rng.randrange(SCALE))
        source.append(dict(job_id=f"syn43-{seed}-{i:03}", submission_time=str(i),
                           duration=str(seconds), deadline=str(i+seconds)))
    rows, labels, total, fallback = [], {}, 0, 0
    for b in range(n//BLOCK):
        batch = source[b*BLOCK:(b+1)*BLOCK]
        jobs, tags, _, cost, missing = legacy.generate(batch, seed*10+b, 30, 3, widths, rates)
        rows.extend(jobs)
        labels.update(tags)
        total += cost
        fallback += missing
    length = (total+LOAD_MS-1)//LOAD_MS
    for i,(job, src) in enumerate(zip(rows,source,strict=True)):
        t = ORIGIN + clock(i,n,length)
        job.update(submission_time=t, deadline=str(t+int(src["duration"])))
    return rows, labels, dict(jobs=n, rounds=length, cost_gpu_ms=total, realized_load=total/(CAPACITY*300000*length),
                              raw_sha256=fingerprint(as_csv(source)), reference_fallback=fallback,
                              duration_seed=430000+seed, assignment_seeds=[seed*10+b for b in range(n//BLOCK)])


def build(base, arena, create=False):
    seeds, n = settings(base)
    old = ROOT/"results/task4_2/freeze.json"
    parent = read_json(old)
    oracle, rates = audit37.primary.load_rates(arena,audit37.primary.ORACLE)
    require(parent["oracle"] == oracle and parent["task37_sha256"] == audit37.code("task3_7_run")
            and parent["matrix37_sha256"] == audit37.code("task3_7_matrix")
            and all(digest(arena/k)==v for k,v in parent["official"].items()), "Reference code or rates changed")
    values, provenance = calibration(arena)
    raw = arena/"resources"/SPEC
    full, = read_json(raw)
    spec = [{k:dict(x,node_num=x["node_num"]//10) for k,x in full.items()}]
    widths = dict(topology(raw).values())
    index = {}
    for cell in cells(seeds):
        rows, labels, details = generate(cell.seed,n,values,widths,rates)
        dest = inputs(base,cell)
        blobs = {TRACE:as_csv(rows), SPEC:encoded(spec), "labels.json":encoded(labels)}
        bins = Counter(max(0,(int(r["submission_time"])-ORIGIN-1)//300) for r in rows)
        info = dict(**details, mix=30,load=3,seed=cell.seed,scenario=cell.scenario,
                    tick_first=ORIGIN,tick_last=ORIGIN+300*details["rounds"], arrival_counts=[bins[i] for i in range(details["rounds"])],
                    cards=dict(Counter(str(r["num_gpu"]) for r in rows)), templates=dict(Counter(labels.values())),
                    models=dict(Counter(r["model_name"] for r in rows)),trace_sha256=fingerprint(blobs[TRACE]),
                    topology_sha256=fingerprint(blobs[SPEC]), labels_sha256=fingerprint(blobs["labels.json"]))
        index[dest.name] = info
        blobs["meta.json"] = encoded(info)
        if create:
            dest.mkdir(parents=True,exist_ok=False)
            for key, payload in blobs.items():
                (dest/key).write_bytes(payload)
        require(set(blobs)=={p.name for p in dest.iterdir()} and
                all((dest/k).read_bytes()==v for k,v in blobs.items()), "Input drift")
    require(set(index)=={p.name for p in (base/"inputs").iterdir()}, "Extra or missing input directories")
    inherited = {k:parent[k] for k in ("versions","oracle","task37_sha256","matrix37_sha256","official")}
    return dict(**inherited, seeds=list(seeds), cells=len(seeds), jobs=n, jobs_per_window=n, policies=list(POLICIES),
                mixes=list(MIXES), settings=[[3,6,False]], capacity=CAPACITY, inputs=index, source_audit=provenance,
                clock="continuous" if n==JOBS else "four_bursts", previous_freeze_sha256=digest(old),
                protocol_sha256=digest(PROTOCOL), holdout_sha256=digest(Path(__file__)),
                trace39_sha256=audit37.code("task3_9_trace"), slots39_sha256=audit37.code("task3_9_slots"))


def check_inputs(base, arena, meta, freeze, rates, plan):
    """Use fractional arithmetic, separate assignments and inclusive clock checks."""
    population = sorted(int(r["duration"]) for r in audit37.primary.source_rows(arena/"traces"/CLOCK)
                        if r["num_gpu"] in ("1","2","4"))
    sources = {}
    for cell in cells(plan["seeds"]):
        n = plan["jobs"]
        src = inputs(base,cell)
        info = plan["inputs"][src.name]
        nodes = audit37.check_topology(arena/"resources"/SPEC,src/SPEC)
        rng = Random(430000+cell.seed)
        raw = []
        for i in range(n):
            pos = Fraction(rng.randrange(10**9)*(len(population)-1),10**9)
            left = int(pos)
            d = int((1-pos+left)*population[left]+(pos-left)*population[left+1]+Fraction(1,2))
            raw.append(dict(job_id=f"syn43-{cell.seed}-{i:03}",submission_time=str(i),duration=str(d),deadline=str(i+d)))
        expected, labels, cost = [], {}, 0
        for b in range(n//160):
            block = raw[b*160:(b+1)*160]
            derived, tags, _ = audit37.derive(block,cell.seed*10+b,30,3,nodes,rates)
            expected.extend(derived)
            labels.update(tags)
        for r in expected:
            width, batch = int(r["num_gpu"]), int(r["batch_size"])
            ms = audit37.reference_ms(rates,dict(nodes.values()),r["model_name"],batch,r["gpu_type"],width)
            cost += ms*width*(int(r["num_iteration"])//5)
        length = ceil(Fraction(cost,3*128*300000))
        for j, r in enumerate(expected):
            fraction = Fraction(j,319) if n == 320 else Fraction(j//40,3)
            t = 300 + ceil(300*length*fraction)
            r.update(submission_time=str(t), deadline=str(t+int(raw[j]["duration"])))
        require(fingerprint(as_csv(raw))==info["raw_sha256"] and expected==audit37.primary.source_rows(src/TRACE)
                and labels==read_json(src/"labels.json") and len(labels)==n and
                info["cost_gpu_ms"]==cost and info["rounds"]==length, "Independent workload reconstruction failed")
        _, assigned = audit37.primary.window(expected,0,length)
        bins = Counter(t for t, _ in assigned.values())
        require(len(assigned)==n and [bins[t] for t in range(length)]==info["arrival_counts"]
                and ((len(bins)==length and max(bins.values())-min(bins.values())<=1) if n==320
                     else len(bins)==4 and set(bins.values())=={40}), "Incorrect arrival schedule")
        fields = dict(trace_sha256=digest(src/TRACE),topology_sha256=digest(src/SPEC),labels_sha256=digest(src/"labels.json"),
                      rounds=length,freeze_sha256=freeze,original_trace_sha256=meta["trace_hashes"]["philly"],
                      original_topology_sha256=meta["topology_sha256"])
        sources[cell.seed] = expected,nodes,labels,fields
    return sources


def prepare(base=BASE,arena=ARENA):
    require(not any((base/name).exists() for name in ("runs","inputs","freeze.json")), "Expected a fresh base")
    base.mkdir(parents=True,exist_ok=True)
    if not (base/".gitignore").exists():
        (base/".gitignore").write_bytes(b"/inputs/\n/runs/\n/ledger_cache/\n/invalid_zero_clock/\n")
    plan = build(base,arena,True)
    meta, rates = audit37.primary.load_rates(arena,audit37.primary.ORACLE)
    check_inputs(base,arena,meta,None,rates,plan)
    write_json(base/"freeze.json",plan)
    return plan


def verify(base=BASE,arena=ARENA):
    plan = read_json(base/"freeze.json")
    require(plan==build(base,arena), "Control design, code or inputs changed")
    return plan


def replay_one(base,arena,index,sha):
    import task3_7_run
    import task3_9_trace
    frozen = read_json(base/"freeze.json")
    require(index in range(len(frozen["seeds"])) and digest(base/"freeze.json")==sha
            and digest(Path(__file__))==frozen["holdout_sha256"]
            and audit37.code("task3_9_trace")==frozen["trace39_sha256"], "Unknown worker or changed pin")
    cell = cells(frozen["seeds"])[index]
    with task3_9_trace.capture(folder(base,cell)):
        task3_7_run.replay(base,arena,cell,sha)


def run(base=BASE,arena=ARENA,workers=8,resume=False):
    plan = verify(base,arena)
    sha = digest(base/"freeze.json")
    pending = []
    for i, cell in enumerate(cells(plan["seeds"])):
        out = folder(base,cell)
        if out.exists():
            require(resume and (out/"schedule.json").is_file() and (out/SLOTS).is_file()
                    and read_json(out/"run.json")["freeze_sha256"]==sha, "Existing or partial controls")
        else:
            pending.append(i)
    env = dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")

    def worker(i):
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"one","--base",str(base),
                        "--arena",str(arena),"--index",str(i),"--sha",sha],env=env,stdout=subprocess.DEVNULL,check=True)
        print("Completed",folder(base,cells(plan["seeds"])[i]).name,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(worker,pending))
    verify(base,arena)


launch = run


def audit(base=BASE,arena=ARENA,workers=4,fresh=False):
    plan = verify(base,arena)
    sha = digest(base/"freeze.json")
    meta, rates = audit37.primary.load_rates(arena,audit37.primary.ORACLE)
    sources = check_inputs(base,arena,meta,sha,rates,plan)
    paths = {folder(base,c):c for c in cells(plan["seeds"])}
    require(set(paths)=={p for p in (base/"runs").iterdir() if p.is_dir()}, "Missing or extra controls")
    items = []
    for path, cell in paths.items():
        raw, nodes, labels, fields = sources[cell.seed]
        replay = audit37.load_run(path)
        audit37.check_manifest(replay,cell,fields)
        audit37.check_jobs(replay,raw,nodes,labels,rates)
        items.append((path,replay,nodes,False))
    hashes = {k:audit37.code(k) for k in (*audit37.AUDIT_MODULES,"task3_8_holdout","task3_9_trace",
                                         "task3_9_slots","task4_3_holdout")}
    check = partial(validate,cache=base/"ledger_cache",rates=rates,fresh=fresh,
                    oracle_hash=meta["gpu_rates_sha256"],auditors=hashes)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(check, items))
    require({row["run"] for row in rows}=={p.name for p in paths}, "Missing ledger")
    for row in rows:
        path = base/"runs"/row["run"]
        slots = verify_slots(path, topology(inputs(base,paths[path])/SPEC))
        require(slots["slot_startups"]==row["jobs"]==plan["jobs"] and
                slots["slot_job_rounds"]==row["observed_job_rounds"] and
                slots["slot_gpu_rounds"]==row["observed_gpu_rounds"] and
                slots["slot_decisions"]+slots["slot_quiet_rounds"]==row["rounds"], "Slot ledger mismatch")
        row["slots"] = slots
        row["artifact_sha256"][SLOTS] = slot_digest(path/SLOTS)
    result = {k:sum(r[k] for r in rows) for k in audit37.TOTALS}
    result.update(cells=len(rows),groups=len(rows),complete_matrix=True,complete_groups=True,runs=rows,
                  capped_cells=0,capped_violations=0,cluster_gpus=CAPACITY,freeze_sha256=sha,
                  gpu_rates_sha256=meta["gpu_rates_sha256"],verified_slot_controls=len(rows),
                  auditor_sha256=hashes["task4_3_holdout"],slot_auditor_sha256=hashes["task3_9_slots"])
    write_json(base/"audit.json",result)
    print("Verified",len(rows),"Share controls and physical slot ledgers")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","verify","run","audit","one"))
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--arena",type=Path,default=ARENA)
    p.add_argument("--workers",type=int,choices=range(1,9),default=8)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--fresh",action="store_true")
    p.add_argument("--index",type=int,help=argparse.SUPPRESS)
    p.add_argument("--sha",help=argparse.SUPPRESS)
    a = p.parse_args()
    base, arena = a.base.resolve(), a.arena.resolve()
    if a.action=="one":
        replay_one(base,arena,a.index,a.sha)
    elif a.action=="run":
        run(base,arena,a.workers,a.resume)
    elif a.action=="audit":
        audit(base,arena,a.workers,a.fresh)
    else:
        plan = (prepare if a.action=="prepare" else verify)(base,arena)
        print(len(plan["inputs"]),"synthetic windows",digest(base/"freeze.json"))


if __name__=="__main__":
    main()
