"""Query exact Arena records. The 'optimal' bucket and plan-degree estimates are separate sources."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json

from inspect_prof_database import ESTIMATE_SOURCE, PRIMARY, estimate_records, load_official, primary_records


@lru_cache(maxsize=2)
def _index(source):
    if source == "optimal":
        rows = primary_records(load_official(PRIMARY)[0])
    else:
        rows, _ = estimate_records(load_official(ESTIMATE_SOURCE)[0])
    index = defaultdict(list)
    for record in rows:
        degree = record["parallel_degrees"]
        key = (record["model_key"], record["gpu_type"], record["num_gpus"], tuple(degree) if degree else "optimal")
        index[key].append(record)
    return index


def query_performance(model_name, gpu_type, num_gpus, parallel_plan, *, device_key=None):
    """Return matches for a full model key, lower-case GPU key, count and plan selector.

    'optimal' selects the original database's category with no known plan ID.
    A (PP, DP, MP) tuple/list selects the separate official Arena estimate file.
    Matches can span placements or multiple candidates with the same degrees.
    Specify device_key to select one exact stored hardware layout.
    """
    if not isinstance(model_name, str) or not model_name or not isinstance(gpu_type, str) or not gpu_type:
        raise ValueError("model_name and gpu_type must be nonempty strings")
    if type(num_gpus) is not int or num_gpus <= 0:
        raise ValueError("num_gpus must be a positive integer")
    if parallel_plan == "optimal":
        source, plan = "optimal", "optimal"
    elif isinstance(parallel_plan, (tuple, list)) and len(parallel_plan) == 3 and all(
            type(n) is int and n > 0 for n in parallel_plan):
        source, plan = "arena_estimate", tuple(parallel_plan)
    else:
        raise ValueError("parallel_plan must be 'optimal' or three positive integers (PP, DP, MP)")

    candidates = _index(source).get((model_name, gpu_type, num_gpus, plan), ())
    if device_key is not None:
        candidates = [row for row in candidates if row["device_key"] == device_key]
    # Copy records and lists so callers cannot mutate the cached index.
    records = [{**row, "parallel_degrees": list(plan) if source == "arena_estimate" else None}
               for row in candidates]
    status = "found" if any(r["status"] == "ok" for r in records) else ("unavailable" if records else "not_found")
    return {"status": status, "source": source, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_name", help="Exact model key, e.g. wide_resnet_1B_256 (includes batch size)")
    parser.add_argument("gpu_type", help="Exact lowercase GPU key, e.g. a40")
    parser.add_argument("num_gpus", type=int)
    parser.add_argument("parallel_plan", help="'optimal' or comma-separated PP,DP,MP")
    parser.add_argument("--device-key", help="Exact locality key, e.g. 2_a40_2_n_2_d")
    args = parser.parse_args()
    try:
        plan = args.parallel_plan if args.parallel_plan == "optimal" else tuple(map(int, args.parallel_plan.split(",")))
        result = query_performance(args.model_name, args.gpu_type, args.num_gpus, plan, device_key=args.device_key)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return {"found": 0, "not_found": 1, "unavailable": 3}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
