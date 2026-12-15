"""Standalone, event-driven closed-loop replay of the frozen Task 3.8 feasibility probes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from math import ceil
import os
from pathlib import Path
from time import perf_counter

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_simulate import HostModel, advance, CATALOG
from task3_1_analysis import measure
import task3_8_matrix as matrix

PERIOD = 300


def workload(directory, rates, nodes):
    """Construct records from the derived arrival table alone. No baseline decisions or outcomes."""
    rows = matrix.prior.prior.source_rows(directory/matrix.prior.TRACE)
    labels = read_json(directory/"labels.json")
    capacities = dict(nodes.values())
    origin = int(rows[0]["submission_time"])
    records = []
    for index, r in enumerate(rows, 1):
        gpu, n = r["gpu_type"], int(r["num_gpu"])
        width = min(capacities[gpu], n)
        key = f"{n//width}_{gpu}_{n//width}_n_{width}_d"
        batch, work = int(r["batch_size"]), int(r["num_iteration"])//5
        model = r["model_name"].replace("__", "_") + "_" + str(batch)
        rate, exact = rates[model][key]
        seconds = round(batch/rate, 3)
        arrive = max(0, (int(r["submission_time"])-origin-1)//PERIOD)
        records.append(dict(job=f"job_{index:03}", arrive_round=arrive, batch=batch,
            model_key=model, input_iter=work, family=r["model_name"].split("__")[0],
            requested_gpus=n, k_samples_per_s=1.1*batch/seconds, reference_seconds=work*seconds,
            reference_device_key=key, reference_source="requested_official_exact" if exact else "requested_native_fallback",
            template=labels[r["job_id"]], remaining_iterations=float(work), debt_s=0, changes=0, queue_s=0))
    return origin, records


def serve(job, layout, old, clock, host, rates):
    """Only placement/width changes attract the Arena-sized charge, not quota-only changes."""
    gpu, n, locations, cpu, ram = layout
    width, extra = divmod(n, len(locations))
    if extra:
        raise ValueError("Invalid node width")
    key = f"{len(locations)}_{gpu}_{len(locations)}_n_{width}_d"
    gpu_rate, direct = rates[job["model_key"]][key]
    nodes = [(a, width, cpu*width, ram*width) for a in locations]
    actual = min(gpu_rate, host.limit(job, nodes))
    changed = not old or old[:3] != layout[:3]
    delay = min(10*n, 40) if changed else 0
    entry = dict(job=job["job"], gpu=gpu, nodes=nodes, gpu_samples_per_s=gpu_rate,
                 effective_samples_per_s=actual, evidence="exact" if direct else "native_fallback",
                 changed=changed, remaining_iterations=job["remaining_iterations"])
    job.setdefault("start_time_s", clock)
    job["changes"] += int(changed)
    job["rate_iterations_per_s"] = actual / job["batch"]
    job["remaining_iterations"], job["debt_s"] = advance(job["remaining_iterations"],
                                                        job["rate_iterations_per_s"], PERIOD, delay)
    return entry, delay


def simulate(planner, host, records, rates, origin, emit):
    arrivals = defaultdict(list)
    for job in records:
        arrivals[job["arrive_round"]].append(job)
    active, previous, evidence = {}, {}, Counter()
    done = step = charges = 0
    schedule = 0.
    released = False
    while done < len(records):
        if step > 250000:
            raise RuntimeError("Incomplete drain")
        clock = origin + PERIOD*step
        new = arrivals.pop(step, [])
        for job in new:
            active[job["job"]] = job
        if released or new:
            t0 = perf_counter()
            layout = planner.plan(active, previous, step)
            schedule += perf_counter()-t0
        else:
            layout = previous
        if active and not layout or not layout.keys() <= active.keys():
            raise ValueError("No service or illegal admission")
        running, pending, finished = [], [], []
        for j, job in active.items():
            if j not in layout:
                pending.append(j)
                job["queue_s"] += PERIOD
                continue
            entry, delay = serve(job, layout[j], previous.get(j), clock, host, rates)
            running.append(entry)
            evidence[entry["evidence"]] += layout[j][1]
            charges += delay
            if not job["remaining_iterations"]:
                job["completion_time_s"] = clock + PERIOD
                job["jct_s"] = PERIOD*(step+1-job["arrive_round"])
                finished.append(j)
        emit(dict(round=step, interval_start_s=clock, pending=pending, running=running))
        for j in finished:
            del active[j]
        released = bool(finished)
        previous = {j: v for j, v in layout.items() if j in active}
        done += len(finished)
        step += 1
    wait = sorted(j["queue_s"] for j in records)
    return dict(**measure(records), stop_reason="drained", rounds=step,
                submitted=len(records), completed=done, charge_s=charges,
                gpu_rounds_by_lookup=dict(evidence), schedule_total_wall_s=schedule,
                schedule_mean_wall_s=schedule/step, p95_queue_s=wait[ceil(.95*done)-1], max_queue_s=wait[-1])


def replay(base, cell, sha):
    import scipy
    from task3_8_plan import Planner
    start = perf_counter()
    out, src = matrix.folder(base, cell), matrix.source(cell)
    if digest(base/"freeze.json") != sha:
        raise ValueError("Changed experiment manifest")
    frozen = read_json(base/"freeze.json")
    for module, code in frozen["modules"].items():
        if digest(Path(__file__).with_name(module+".py")) != code:
            raise ValueError("Code drift "+module)
    meta = read_json(matrix.SOURCES/"freeze.json")["inputs"][src.name]
    for key, name in (("trace", matrix.prior.TRACE), ("topology", matrix.prior.SPEC), ("labels", "labels.json")):
        if digest(src/name) != meta[key+"_sha256"]:
            raise ValueError(f"Changed input {name}")
    graph = topology(src/matrix.prior.SPEC)
    gpu_table = matrix.prior.prior.ORACLE/"gpu_rates.json"
    if digest(CATALOG) != frozen["oracle"]["catalog_sha256"] or digest(gpu_table) != frozen["oracle"]["gpu_rates_sha256"]:
        raise ValueError("GPU/host profile drift")
    rates, catalog = read_json(gpu_table), read_json(CATALOG)
    origin, records = workload(src, rates, graph)
    planner = Planner(graph, rates, catalog, cell.cpu, cell.policy)
    host = HostModel(catalog, "share", cell.cpu, 62.5, "cards")
    out.mkdir(parents=True, exist_ok=False)
    with gzip.open(out/"rounds.jsonl.gz", "wt", encoding="utf8", compresslevel=2) as f:
        def emit(row):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
        metrics = simulate(planner, host, records, rates, origin, emit)
    manifest = dict(**cell._asdict(), origin=origin, freeze_sha256=sha, rounds=meta["rounds"],
        trace_sha256=meta["trace_sha256"], topology_sha256=meta["topology_sha256"],
        labels_sha256=meta["labels_sha256"], scipy=scipy.__version__, ram=62.5,
        supply=1.1, planner_stats=dict(planner.stats), wall_seconds=perf_counter()-start)
    write_json(out/"jobs.json", records)
    write_json(out/"run.json", manifest)
    write_json(out/"metrics.json", metrics)
    return out.name, round(manifest["wall_seconds"], 2)


def launch(args):
    return replay(*args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=matrix.BASE)
    p.add_argument("--arena", type=Path, default=matrix.ARENA)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--first", type=int, help="Run a prefix to check integration")
    a = p.parse_args()
    base = a.base.resolve()
    matrix.verify(base, a.arena.resolve())
    sha = digest(base/"freeze.json")
    pending = []
    for cell in matrix.CELLS[:a.first]:
        out = matrix.folder(base, cell)
        if not out.exists():
            pending.append((base, cell, sha))
        elif not a.resume or not (out/"metrics.json").is_file() or read_json(out/"run.json")["freeze_sha256"] != sha:
            p.error("Refusing existing, incomplete or stale replay "+str(out))
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    print(len(pending), "pending", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, result in enumerate(pool.map(launch, pending), 1):
            print(i, *result, flush=True)
    matrix.verify(base, a.arena.resolve())
