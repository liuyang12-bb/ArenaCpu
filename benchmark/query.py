"""Query measured CPU-only throughput or explicitly bounded interpolation."""

import argparse
import json
from pathlib import Path

SUMMARY = Path(__file__).resolve().parents[1] / "data" / "cpu_benchmark" / "processed" / "summary.json"
SCENARIOS = {"wide_resnet": "jpeg_augment", "gpt_online": "gpt_online", "gpt_preprocessed": "gpt_preprocessed"}


def bracket(points, target):
    lo = max((x for x in points if x <= target), default=None)
    hi = min((x for x in points if x >= target), default=None)
    if lo is None or hi is None:
        return None
    if lo == hi:
        return [(lo, 1.0)]
    return [(lo, (hi - target) / (hi - lo)), (hi, (target - lo) / (hi - lo))]


def get_data_pipeline_throughput(workload, cpu_cores, workers, batch_size, prefetch_factor, *,
                                 sequence_length=None, affinity_kind=None, summary_path=SUMMARY):
    """Return CPU-only results for a documented scenario and exact settings.

    GPT requires a scenario-qualified workload string. It defaults to 512-token
    sequences if sequence_length is omitted. A zero-worker lookup uses None
    for prefetch_factor. Extrapolation is flagged and never produces a value.
    """
    if workload not in SCENARIOS:
        raise ValueError(f"workload must be one of {sorted(SCENARIOS)}")
    if (type(cpu_cores) is not int or cpu_cores <= 0 or type(workers) is not int or workers < 0 or
            type(batch_size) is not int or batch_size <= 0 or
            (workers == 0 and prefetch_factor is not None) or (workers > 0 and (type(prefetch_factor) is not int or prefetch_factor <= 0))):
        raise ValueError("Use positive integer CPU/batch sizes, nonnegative workers and prefetch=None only for workers=0")
    gpt = workload != "wide_resnet"
    if gpt and sequence_length is None:
        sequence_length = 512
    if (gpt and (type(sequence_length) is not int or sequence_length <= 0)) or (not gpt and sequence_length is not None):
        raise ValueError("sequence_length must be a positive int for GPT or None for Wide-ResNet")
    if affinity_kind not in (None, "physical", "logical"):
        raise ValueError("affinity_kind must be physical or logical")
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if affinity_kind is None:
        affinity_kind = "physical" if cpu_cores <= summary["machine"]["physical_cores"] else "logical"
    scenario = SCENARIOS[workload]
    metric = "tokens_per_second" if gpt else "samples_per_second"
    context = {"scenario": scenario, "sequence_length": sequence_length, "batch_size": batch_size,
               "prefetch_factor": prefetch_factor, "affinity_kind": affinity_kind,
               "dataset": summary["datasets"]["gpt" if gpt else "wide_resnet"],
               "cpu_model": summary["machine"]["cpu_model"], "cache_mode": summary["cache_mode"],
               "implementation_commit": summary["implementation_commit"], "source": "Task 2 measured CPU pipeline"}
    result = {"status": "not_found", "predicted_throughput": None, "measured_throughput": None,
              "throughput_unit": "tokens/s" if gpt else "samples/s", "cpu_seconds_per_sample": None,
              "cpu_seconds_per_token": None, "memory_requirement": None, "confidence_interval": None,
              "provenance": context, "applicable_range": None}
    rows = [r for r in summary["configs"] if r["eligible"] and r["scenario"] == scenario and r["batch_size"] == batch_size
            and r["sequence_length"] == sequence_length]
    if not rows:
        return result
    valid_kinds = {kind: sorted({r["cpu_cores"] for r in rows if r["affinity_kind"] == kind})
                   for kind in ("physical", "logical")}
    result["applicable_range"] = {"cpu_levels_by_affinity": valid_kinds,
                                  "worker_levels": sorted({r["num_workers"] for r in rows}),
                                  "supported_prefetch_factors": sorted({r["prefetch_factor"] for r in rows},
                                                                      key=lambda n: -1 if n is None else n)}
    all_cpus = valid_kinds[affinity_kind]
    all_workers = result["applicable_range"]["worker_levels"]
    # Flag requests outside the measured range even if their other controls do not match.
    if not bracket(all_cpus, cpu_cores) or not bracket(all_workers, workers):
        result["status"] = "extrapolation"
        return result
    pairs = {(r["cpu_cores"], r["num_workers"]): r for r in rows if r["affinity_kind"] == affinity_kind
             and r["prefetch_factor"] == prefetch_factor}
    if not pairs:
        return result
    cpus = bracket({c for c, _ in pairs}, cpu_cores)
    loader_workers = bracket({w for _, w in pairs}, workers)
    if cpus is None or loader_workers is None:
        result["status"] = "extrapolation"
        return result
    try:
        corners = [(pairs[c, w], cw * ww) for c, cw in cpus for w, ww in loader_workers]
    except KeyError:
        context["reason"] = "Missing measured corner under identical batch, prefetch and affinity controls"
        return result

    def mean_of(field):
        stats = [row["stats"].get(field) for row, _ in corners]
        return sum(s["mean"] * weight for s, (_, weight) in zip(stats, corners, strict=True)) if all(stats) else None

    through = mean_of(metric)
    exact = len(corners) == 1
    performance = [row["stats"][metric] for row, _ in corners]
    # A corner envelope is intentionally wider than a weighted mean of CI endpoints.
    ci = {"level": 0.95, "lower": min(s["ci95_low"] for s in performance),
          "upper": max(s["ci95_high"] for s in performance),
          "method": "student_t_across_repeats" if exact else "envelope_of_measured_95pct_intervals"}
    result.update(status="measured" if exact else "interpolation", predicted_throughput=through,
                  measured_throughput=through if exact else None, confidence_interval=ci,
                  cpu_seconds_per_sample=mean_of("cpu_seconds_per_sample"), cpu_seconds_per_token=mean_of("cpu_seconds_per_token"),
                  memory_requirement={"peak_sum_rss_mb": max(r["stats"]["peak_memory_mb"]["max"] for r, _ in corners),
                                      "peak_private_commit_mb": max((r["stats"]["peak_private_commit_mb"]["max"]
                                              for r, _ in corners if r["stats"]["peak_private_commit_mb"]), default=None),
                                      "basis": "maximum sampled peak among measured repeats/corners"})
    context["measured_configs"] = [{"config_id": r["config_id"], "weight": w, "run_ids": r["run_ids"]} for r, w in corners]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=SCENARIOS)
    parser.add_argument("cpu_cores", type=int)
    parser.add_argument("workers", type=int)
    parser.add_argument("batch_size", type=int)
    parser.add_argument("prefetch", help="Integer or 'none' with zero workers")
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--affinity-kind", choices=("physical", "logical"))
    args = parser.parse_args()
    result = get_data_pipeline_throughput(args.workload, args.cpu_cores, args.workers, args.batch_size,
                                          None if args.prefetch == "none" else int(args.prefetch),
                                          sequence_length=args.sequence_length, affinity_kind=args.affinity_kind)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
