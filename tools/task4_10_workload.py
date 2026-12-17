"""Independent Task 4.10 workloads, without consulting any policy outputs."""
from collections import Counter
from pathlib import Path
from random import Random

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task3_3_audit import ORACLE
import task4_3_holdout as h
import task4_5_matrix as mq
from task4_8d_catalog import rows as catalog


PARENT = ROOT / "results/task4_8/background/freeze.json"
PANELS = {"datamix": tuple(range(51001, 51009)), "vision": tuple(range(51101, 51109))}
SEEDS = PANELS["datamix"] + PANELS["vision"]
MODELS = (("wide_resnet__500M", 256), ("moe__690M", 256), ("bert__760M", 128))
# Exact per-160-job counts. Rows follow MODELS and columns are 1/2/4 GPUs.
MIX = {"datamix": ((19, 58, 19), (8, 24, 8), (5, 14, 5)),
       "vision": ((12, 90, 26), (2, 11, 3), (2, 11, 3))}
TAGS = {"datamix": (40, 60, 60), "vision": (16, 72, 72)}


def panel(seed):
    return next(p for p in PANELS if seed in PANELS[p])


def assignment(seed, block):
    rng = Random(10*seed + block)
    specs = []
    for (model, batch), sizes in zip(MODELS, MIX[panel(seed)], strict=True):
        for n, count in zip((1, 2, 4), sizes, strict=True):
            if n == 1:
                types = ["a100", "v100", "a40"]
                if model == "moe__690M":
                    types.append("a10")
            elif n == 2:
                types = ["a100", "a10", "a40"]
            else:
                types = ["a10"] if model == "wide_resnet__500M" else ["a10", "a40"]
            rng.shuffle(types)
            specs.extend((model, batch, n, types[k % len(types)]) for k in range(count))
    tags = [name for name, count in zip(("low_sensitivity", "cpu_sensitive", "cpu_cache_sensitive"),
                                        TAGS[panel(seed)], strict=True) for _ in range(count)]
    rng.shuffle(specs)
    rng.shuffle(tags)
    require(len(specs) == len(tags) == 160, "assignment counts")
    return zip(specs, tags, strict=True)


def window(seed, values, widths, rates, plans, topology):
    rng = Random(430000 + seed)
    raw, jobs, labels = [], [], {}
    cost, cross = 0, 0
    calibration, requests = Counter(), Counter()
    for block in (0, 1):
        for (model, batch, n, gpu), tag in assignment(seed, block):
            i = len(jobs)
            key = f"syn410-{seed}-{i:03}"
            d = h.interpolate(values, rng.randrange(h.SCALE))
            raw.append(dict(job_id=key, submission_time=str(i), duration=str(d), deadline=str(i+d)))
            mk = model.replace("__", "_") + f"_{batch}"
            width = min(n, widths[gpu])
            hosts = n // width
            dk = f"{hosts}_{gpu}_{hosts}_n_{width}_d"
            # The WRN and BERT A10 singletons have no direct entry. Use an
            # explicit A40 work reference, never a fabricated A10 singleton.
            ref = "a40" if gpu == "a10" and model != "moe__690M" else gpu
            single, supported = h.legacy.period(rates, widths, model, batch, ref, 1)
            period, direct = h.legacy.period(rates, widths, model, batch, gpu, n)
            require(supported and direct and (n == 1 or (mk, dk) in plans), (mk, dk))
            work = (1000*d + single//2)//single
            require(work > 0, "zero iterations")
            cost += n * period * work
            cross += int(ref != gpu)
            requests[mk + "/" + dk] += 1
            calibration[mk + "/" + ref] += 1
            jobs.append(dict(job_id=key, submission_time=i, num_iteration=5*work, model_name=model,
                             deadline=d, batch_size=batch, num_gpu=n, gpu_type=gpu))
            labels[key] = tag
    length = (cost+h.LOAD_MS-1)//h.LOAD_MS
    bins = Counter()
    for i, j in enumerate(jobs):
        t = h.ORIGIN + h.clock(i, h.JOBS, length)
        j.update(submission_time=t, deadline=str(t+j["deadline"]))
        bins[max(0, (t-h.ORIGIN-1)//300)] += 1
    require(len(labels) == h.JOBS and sum(bins.values()) == 320 and max(bins) == length-1,
            "continuous arrival range")
    blobs = {h.TRACE: h.as_csv(jobs), h.SPEC: topology, "labels.json": h.encoded(labels)}
    meta = dict(seed=seed, panel=panel(seed), jobs=320, mix=30, load=3, scenario="m30_l3",
                rounds=length, cost_gpu_ms=cost, realized_load=cost/(128*300000*length),
                raw_sha256=h.fingerprint(h.as_csv(raw)), reference_fallback=0,
                duration_seed=430000+seed, assignment_seeds=[10*seed, 10*seed+1],
                tick_first=h.ORIGIN, tick_last=h.ORIGIN+300*length,
                arrival_counts=[bins[i] for i in range(length)],
                cards=dict(Counter(str(j["num_gpu"]) for j in jobs)),
                models=dict(Counter(j["model_name"] for j in jobs)),
                templates=dict(Counter(labels.values())), requests=dict(requests),
                calibration_gpu_counts=dict(calibration), cross_gpu_calibrations=cross,
                trace_sha256=h.fingerprint(blobs[h.TRACE]), topology_sha256=h.fingerprint(topology),
                labels_sha256=h.fingerprint(blobs["labels.json"]))
    blobs["meta.json"] = h.encoded(meta)
    return meta, blobs


def prepare(base, create=False):
    """Materialize only holdout inputs/levels or reconstruct and verify them without writing."""
    root = Path(base) / "holdout"
    old = read_json(PARENT)
    require(digest(ORACLE/"gpu_rates.json") == old["oracle"]["gpu_rates_sha256"], "GPU rates")
    rates = read_json(ORACLE/"gpu_rates.json")
    plans = {(r["model_key"], r["device_key"]) for r in catalog("strict_candidates.csv")
             if r["complete_degree_set"] == "True" and r["source"] == "arena_estimate"}
    values, provenance = h.calibration(h.ARENA)
    require(provenance == read_json(h.BASE/"freeze.json")["source_audit"], "duration calibration")
    resource = h.ARENA / "resources" / h.SPEC
    widths = dict(h.topology(resource).values())
    spec, = read_json(resource)
    scaled = {k: dict(v, node_num=v["node_num"]//10) for k, v in spec.items()}
    require(sum(widths[k]*v["node_num"] for k, v in scaled.items()) == 128, "topology")
    topology = h.encoded([scaled])
    require(h.fingerprint(topology) == old["inputs"]["m30_l3_s4801"]["topology_sha256"], "topology drift")
    inputs, levels = {}, {}
    if create:
        require(not any((root / f).exists() for f in ("inputs", "levels")), "expected fresh workload")
    for seed in SEEDS:
        dest = root / "inputs" / f"m30_l3_s{seed}"
        inputs[dest.name], blobs = window(seed, values, widths, rates, plans, topology)
        labels = root / "levels" / f"balanced_s{seed}.json"
        priorities = mq.generate("balanced", seed)
        if create:
            dest.mkdir(parents=True)
            for filename, data in blobs.items():
                (dest / filename).write_bytes(data)
            write_json(labels, priorities)
        require(set(blobs) == {p.name for p in dest.iterdir()} and
                all((dest / k).read_bytes() == v for k, v in blobs.items()), dest.name)
        require(read_json(labels) == priorities, labels.name)
        levels[labels.name] = digest(labels)
    for directory, expected in (("inputs", inputs), ("levels", levels)):
        require(set(expected) == {p.name for p in (root / directory).iterdir()}, directory)
    fixed = {k: old[k] for k in ("task37_sha256", "matrix37_sha256", "versions", "official", "oracle", "jobs")}
    return dict(**fixed, levels=levels, inputs=inputs, periods={"balanced": 12},
                modules=old["modules"] | {"task4_10_workload": digest(Path(__file__))},
                source_audit=provenance, seeds=list(SEEDS), clock="continuous",
                workload_parent_sha256=digest(PARENT))
