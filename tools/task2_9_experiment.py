"""Execute and summarize the paired Task 2.9 closed-loop experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
from math import ceil, sqrt
import os
from pathlib import Path
import shutil
from statistics import fmean, stdev
import subprocess
import sys

from task2_8_prepare import ARENA, ROOT, digest, read_json, write_json
from task2_9_profiles import CATALOG


RUNNER = Path(__file__).with_name("task2_9_simulate.py")
OUT = ROOT / "results/task2_9"
SEEDS = (2901, 2902, 2903)


def matrix(max_drain_rounds, central_drain_rounds):
    yield "r_native", "native", {}
    yield "r_segmented", "unlimited", {"overhead": "zero"}
    for cpu in (6, 3):
        for percent in (0, 20, 50, 80):
            for seed in (SEEDS if percent else SEEDS[:1]):
                for policy in ("prop", "share"):
                    options = dict(cpu=cpu, percent=percent, seed=seed)
                    if percent:
                        options["max_drain_rounds"] = max_drain_rounds
                    yield f"c{cpu}_mix{percent}_s{seed}_{policy}", policy, options
    for name, options in (
        ("ram125", {"ram": 125}), ("supply080", {"supply": .8}), ("supply125", {"supply": 1.25}),
        ("central", {"input_map": "central"}), ("uniform", {"input_map": "uniform"}),
    ):
        for policy in ("prop", "share"):
            horizon = central_drain_rounds if name == "central" else max_drain_rounds
            yield f"c6_mix50_s2901_{name}_{policy}", policy, dict(
                percent=50, max_drain_rounds=horizon, **options)


def execute(spec, arena, out, rounds):
    name, policy, options = spec
    path = out / name
    path.mkdir(parents=True, exist_ok=True)
    if (path / "metrics.json").is_file() and (path / "run.json").is_file():
        record = read_json(path / "run.json")
        if ("wall_seconds" in record and record["rounds"] == rounds and record["policy"] == policy
                and record["executor_sha256"] == digest(RUNNER) and record["catalog_sha256"] == digest(CATALOG)
                and all(record[key] == value for key, value in options.items())
                and (path / "stdout.log.gz").is_file() and (path / "stderr.log").is_file()):
            return name, read_json(path / "metrics.json")

    command = [sys.executable, "-B", "-u", str(RUNNER), policy, "--arena", str(arena),
               "--out", str(path), "--rounds", str(rounds)]
    for key, value in options.items():
        command.extend((f"--{key.replace('_', '-')}", str(value)))
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONPATH="",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (path / "stdout.log").open("wb") as stdout, (path / "stderr.log").open("wb") as stderr:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, check=False).returncode
    if code:
        raise RuntimeError(f"{name} failed ({code}): {(path / 'stderr.log').read_text(errors='replace')[-1800:]}")
    with (path / "stdout.log").open("rb") as source, gzip.open(path / "stdout.log.gz", "wb") as target:
        shutil.copyfileobj(source, target)
    (path / "stdout.log").unlink()
    return name, read_json(path / "metrics.json")


def paired(first, second, selection=None):
    a = {r["job"]: r for r in first}
    b = {r["job"]: r for r in second}
    inputs = ("model_key", "batch", "input_iter", "arrive_round", "template", "k_samples_per_s")
    if a.keys() != b.keys() or any(a[key][field] != b[key][field] for key in a for field in inputs):
        raise ValueError("Paired inputs differ")
    ids = [key for key, r in a.items() if selection is None or r["template"] in selection]
    if not ids or any("jct_s" not in a[key] or "jct_s" not in b[key] for key in ids):
        return None
    aa = fmean(a[key]["jct_s"] for key in ids)
    bb = fmean(b[key]["jct_s"] for key in ids)
    p95 = ceil(.95 * len(ids)) - 1
    changes = [{"job": key, "model_key": a[key]["model_key"], "difference_s": a[key]["jct_s"] - b[key]["jct_s"]}
               for key in ids]
    changes.sort(key=lambda change: -abs(change["difference_s"]))
    leave_one_out = []
    if len(ids) > 1:
        for key in ids:
            prop_sum = aa * len(ids) - a[key]["jct_s"]
            diff_sum = (aa - bb) * len(ids) - (a[key]["jct_s"] - b[key]["jct_s"])
            leave_one_out.append(100 * diff_sum / prop_sum)
    return {"jobs": len(ids), "prop_jct_s": aa, "share_jct_s": bb, "difference_s": aa - bb,
            "relative_percent": 100 * (aa - bb) / aa,
            "prop_p95_jct_s": sorted(a[key]["jct_s"] for key in ids)[p95],
            "share_p95_jct_s": sorted(b[key]["jct_s"] for key in ids)[p95],
            "prop_queue_s": fmean(a[key]["queue_s"] for key in ids),
            "share_queue_s": fmean(b[key]["queue_s"] for key in ids),
            "share_faster_jobs": sum(b[key]["jct_s"] < a[key]["jct_s"] for key in ids),
            "share_slower_jobs": sum(b[key]["jct_s"] > a[key]["jct_s"] for key in ids),
            "largest_absolute_job_differences": changes[:3],
            "leave_one_out_percent_range": [min(leave_one_out), max(leave_one_out)] if leave_one_out else None}


def summarize(out, specs):
    entries = {}
    labels = {"cpu_sensitive", "cpu_cache_sensitive"}
    for name, policy, _ in specs:
        if policy != "prop":
            continue
        prefix = name.removesuffix("_prop")
        endpoints = [out / f"{prefix}_{mode}" for mode in ("prop", "share")]
        if not all((path / "metrics.json").is_file() for path in endpoints):
            continue
        a, b = [read_json(path / "jobs.json") for path in endpoints]
        gpu_hours = sum(r["reference_seconds"] * r["requested_gpus"] for r in a) / 3600
        sensitive_hours = sum(r["reference_seconds"] * r["requested_gpus"] for r in a
                              if r["template"] in labels) / 3600
        metrics = [read_json(path / "metrics.json") for path in endpoints]
        actual_shares = []
        for row in metrics:
            gpu_rounds = row["gpu_rounds_by_template"]
            actual_shares.append(sum(gpu_rounds.get(label, 0) for label in labels) / sum(gpu_rounds.values()))
        entries[prefix] = {"all": paired(a, b), "sensitive": paired(a, b, labels),
                           "other": paired(a, b, {"legacy", "low_sensitivity"}),
                           "reference_gpu_hours": gpu_hours, "reference_sensitive_fraction": sensitive_hours / gpu_hours,
                           "prop_actual_sensitive_fraction": actual_shares[0],
                           "share_actual_sensitive_fraction": actual_shares[1],
                           "prop_metrics": metrics[0], "share_metrics": metrics[1]}
    aggregate = {}
    for cpu in (3, 6):
        for percent in (0, 20, 50, 80):
            key = f"c{cpu}_mix{percent}"
            rows = [entries[prefix]["all"] for seed in SEEDS if (prefix := f"{key}_s{seed}") in entries]
            if rows and all(rows):
                values = [row["relative_percent"] for row in rows]
                aggregate[key] = {"paired_seeds": len(rows), "mean_improvement_percent": fmean(values),
                                  "mean_difference_s": fmean(row["difference_s"] for row in rows),
                                  "95pct_t_interval_half_width_percent": 4.30265273 * stdev(values) / sqrt(3)
                                  if len(rows) == 3 else None}
    controls = {name: read_json(out / name / "metrics.json") for name in ("r_native", "r_segmented")
                if (out / name / "metrics.json").is_file()}
    write_json(out / "summary.json", {"comparisons": entries, "aggregate": aggregate, "controls": controls})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--out", type=Path, default=OUT / "runs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=240)
    parser.add_argument("--max-drain-rounds", type=int, default=30000)
    parser.add_argument("--central-drain-rounds", type=int, default=60000)
    parser.add_argument("--select", action="append", help="Run names starting with any selected prefix")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    specs = list(matrix(args.max_drain_rounds, args.central_drain_rounds))
    selected = [run for run in specs if not args.select or any(run[0].startswith(x) for x in args.select)]
    if not selected or min(args.workers, args.max_drain_rounds, args.central_drain_rounds) <= 0:
        parser.error("No matching runs or invalid worker count")
    out, arena = args.out.resolve(), args.arena.resolve()
    if args.summarize_only:
        summarize(out, specs)
        return
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, run, arena, out, args.rounds): run[0] for run in selected}
        for future in as_completed(futures):
            try:
                name, metrics = future.result()
                print(f"{name}: {metrics['completed']}/{metrics['submitted']}, "
                      f"{metrics['rounds']} rounds, JCT {metrics['mean_jct_s']}", flush=True)
            except Exception as error:
                failures.append(futures[future])
                print(str(error), file=sys.stderr, flush=True)
    summarize(out, specs)
    if failures:
        raise SystemExit(f"Failed runs: {', '.join(failures)}")


if __name__ == "__main__":
    main()
