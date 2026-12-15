"""Read-only reproduction of the CPU measurements and input provenance.

Run with Python 3.10+ from any directory. JSON goes to stdout. No simulation,
GPU calls, benchmark measurements or pickle deserialization are performed.
"""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev


ROOT = Path(__file__).resolve().parents[3]
if (ROOT / "ArenaCpu-publish" / "results").is_dir():
    ROOT = ROOT / "ArenaCpu-publish"
WARM = "data/cpu_benchmark/224x224/raw/warm_trials.jsonl"
DUAL = "results/task2_8/cpu/trials.jsonl"
CAT = "data/arena/task2_9/host_profiles.json"
T95 = {3: 4.302652729696142, 5: 2.7764451051977987}


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(name):
    return json.loads((ROOT / name).read_bytes())


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def grouped(name, trial, cfg, block, repeats):
    plan = read((ROOT / name).with_name("plan.json"))
    by_id = {r[trial]: r for r in plan["runs"]}
    by_cfg = defaultdict(dict)
    with (ROOT / name).open(encoding="utf-8-sig") as src:
        for line in src:
            r = json.loads(line)
            ref = by_id.pop(r[trial])
            check(all(r[k] == v for k, v in ref.items()), "Unexpected trial")
            check(r["wall_seconds"] >= plan["measurement_seconds"], "Truncated trial")
            if name == WARM:
                check(r["warmup_actual_seconds"] >= plan["warmup_seconds"] and
                      r["cache_mode"] == "warm", "Unexpected preheating protocol")
            else:
                check(all(t["wall_seconds"] >= plan["warmup_seconds"] for t in r["warmup"]),
                      "Truncated warmup")
                check(sum(t["processed_images"] for t in r["per_loader"]) == r["processed_images"],
                      "Unexpected loader count")
            check(r[block] not in by_cfg[r[cfg]], "Duplicate repeat")
            by_cfg[r[cfg]][r[block]] = r
    check(not by_id, "Missing trials")
    check(all(set(group) == set(range(1, repeats+1)) for group in by_cfg.values()), "Missing repeats")
    return {k: [d[b] for b in sorted(d)] for k, d in sorted(by_cfg.items())}


def rate(r):
    return r["processed_images"] / r["wall_seconds"]


def first(r):
    return rate(r["per_loader"][0])


def compute():
    rows = []

    def emit(exp, cfg, metric, value, unit, source, n=1, lo=None, hi=None):
        rows.append(dict(experiment=exp, config=cfg, metric=metric, value=value, unit=unit,
                         n=n, lo95=lo, hi95=hi, source=source))

    def samples(exp, cfg, metric, values, unit, source):
        # Two-sided Student t interval over trial means or within-block effects.
        x = list(values)
        mu = fmean(x)
        err = T95[len(x)] * stdev(x) / sqrt(len(x))
        emit(exp, cfg, metric, mu, unit, source, len(x), mu-err, mu+err)

    warm = grouped(WARM, "run_id", "config_id", "replicate", 5)
    dual = grouped(DUAL, "id", "config", "block", 3)
    for name, group in warm.items():
        samples("task2_7", name, "aggregate", map(rate, group), "images/s", WARM)
        samples("task2_7", name, "cpu_time",
                (1000*r["cpu_seconds"]/r["processed_images"] for r in group), "CPU ms/image", WARM)
        for stage in ("file_read", "jpeg_decode", "resize", "normalize_and_to_float32"):
            samples("task2_7", name, stage,
                    (1000*r["stage_wall_seconds"][stage]/r["processed_images"] for r in group),
                    "worker wall ms/image", WARM)
    for name, group in dual.items():
        samples("task2_8", name, "aggregate", map(rate, group), "images/s", DUAL)
        samples("task2_8", name, "first_loader", map(first, group), "images/s", DUAL)
        sizes = {r["distinct_nominal_queue_bytes"] for r in group}
        check(len(sizes) == 1, "Inconsistent queue size")
        emit("task2_8", name, "buffer", sizes.pop()/2**20, "MiB", DUAL, len(group))
    comparisons = [
        ("solo_2c_pf2", "pair_2c_pf2", first),
        ("solo_2c_pf2", "pair_2c_pf2", rate),
        ("pair_2c_pf2", "pair_4c_pf2", rate),
        ("pair_4c_pf2", "pair_4c_split_pf2", rate),
        ("pair_4c_pf2", "pair_4c_pf1", rate),
    ]
    for a, b, f in comparisons:
        samples("task2_8_paired", a+" -> "+b, "first_loader" if f == first else "aggregate",
                (100*(f(v)/f(u)-1) for u, v in zip(dual[a], dual[b], strict=True)), "%", DUAL)

    cat = read(CAT)
    for src in ("optimal", "synergy"):
        meta = cat["sources"][src]
        check(digest(meta["path"]) == meta["sha256"], "Changed profile input")
    ext_path = cat["sources"]["synergy"]["path"]
    ext = read(ext_path)
    for name, table in cat["templates"].items():
        raw = ext["profiles"][table["reference_model"]]
        for cpu, ram in [(6, 62.5), (12, 62.5), (12, 125)]:
            value = raw["normalized_throughput"][ext["cpu_cores"].index(cpu)][
                ext["host_memory_gb"].index(ram)] / raw["peak_speedup"]
            stored = table["fractions"][cat["cpu_per_gpu"].index(cpu)][cat["ram_gb_per_gpu"].index(ram)]
            check(isclose(stored, value), "Template mismatch")
            emit("host_template", name, f"response_{cpu}c_{ram}GB", value, "fraction of peak", ext_path)

    optimal = cat["sources"]["optimal"]["path"]
    with (ROOT / optimal).open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    ok = {(r["model_key"], r["device_key"]) for r in records if r["status"] == "ok"
          and 0 < float(r["iteration_time_s"]) <= 300}
    check(ok == {(r["model_key"], r["device_key"]) for r in cat["optimal"]}, "GPU catalog mismatch")
    emit("gpu_input", "optimal", "total", len(records), "records", optimal)
    emit("gpu_input", "optimal", "usable", len(ok), "records", optimal)
    counts = Counter()
    source = "results/task4_5/runs/balanced_s{seed}_share_fifo/jobs.json"
    for seed in range(4601, 4609):
        jobs = read(source.format(seed=seed))
        check(len(jobs) == 320, "Missing jobs")
        for j in jobs:
            exact = (j["model_key"], j["reference_device_key"]) in ok
            tag = "requested_official_exact" if exact else "requested_native_fallback"
            check(tag == j["reference_source"], "GPU reference provenance mismatch")
            check(isclose(j["k_samples_per_s"], 1.1*j["batch"]*j["input_iter"]/j["reference_seconds"]),
                  "Host supply anchor mismatch")
            counts[tag] += 1
    for tag, count in sorted(counts.items()):
        emit("gpu_input", "initial_reference", tag, count, "jobs", source, 8)
    return rows


def exposure():
    """Descriptive GPU-card-round accounting, before reconfiguration costs.

    Split 1-V/G at T=min(G, K*n/q). V is the recorded effective speed.
    This decomposition holds the observed GPU configuration fixed. It does
    not estimate a counterfactual schedule, GPU idle time or JCT gain.
    """
    rows = []
    for policy in ("share_fifo", "joint_fifo", "joint_short"):
        path = "results/task4_5/runs/balanced_s{seed}_" + policy
        source = path + "/rounds.jsonl.gz + jobs.json"
        c = Counter()
        for seed in range(4601, 4609):
            run = ROOT / path.format(seed=seed)
            jobs = {r["job"]: r for r in read(run / "jobs.json")}
            check(len(jobs) == 320, "Missing exposure inputs")
            with gzip.open(run / "rounds.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    for a in json.loads(line)["running"]:
                        j = jobs[a["job"]]
                        n = sum(x[1] for x in a["nodes"])
                        g, v = a["gpu_samples_per_s"], a["effective_samples_per_s"]
                        t = min(g, j["k_samples_per_s"] * n / j["requested_gpus"])
                        check(n > 0 and 0 < v <= t + 1e-7, "Invalid GPU or host speed")
                        c["total"] += n
                        c["host_bound"] += n * (v < g - 1e-7)
                        c["quota_bound"] += n * (v < t - 1e-7)
                        c["native_fallback"] += n * (a["evidence"] == "native_fallback")
                        c["total_" + j["template"]] += n
                        c["quota_bound_" + j["template"]] += n * (v < t - 1e-7)
                        c["normalized_loss"] += n * (1 - v/g)
                        c["anchor_loss"] += n * (1 - t/g)
                        c["quota_loss"] += n * (t-v)/g
        check(isclose(c["normalized_loss"], c["anchor_loss"] + c["quota_loss"]),
              "Loss accounting failed")
        def emit(metric, value, unit):
            rows.append(dict(experiment="task4_5_balanced_exposure", config=policy, metric=metric,
                             value=value, unit=unit, n=8, lo95=None, hi95=None, source=source))
        for key, value in sorted(c.items()):
            if key.endswith("_loss"):
                emit(key, 100 * value / c["total"], "percentage points")
            else:
                emit(key, value, "GPU-rounds")
        for k in ("host_bound", "quota_bound", "native_fallback"):
            emit(k + "_pct", 100 * c[k] / c["total"], "% of allocated GPU-rounds")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-exposure", action="store_true",
                        help="Also account for host limits in 24 existing job/round ledgers.")
    args = parser.parse_args()
    print(json.dumps(compute() + (exposure() if args.with_exposure else []), indent=2, allow_nan=False))
