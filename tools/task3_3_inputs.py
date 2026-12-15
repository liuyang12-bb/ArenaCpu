"""Check held-out identities, original timestamps, GPU rates and warm/background cohorts."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path
from statistics import median

from task2_8_prepare import digest, write_json
from task3_3_audit import ARENA, ORACLE, SPEC, load_rates, require, source_rows, topology, window, model
from task3_3_run import BASE, COUNTS, TRACES


def ids(arrivals):
    values = [r["job_id"] for _, r in arrivals.values()]
    require(len(set(values)) == len(values), "Repeated raw job ID")
    return set(values)


def overlap(sets):
    result = {f"{k1}/{k2}": len(sets[k1] & sets[k2]) for k1, k2 in combinations(sets, 2)}
    require(not any(result.values()), "Overlap with development jobs or across held-out traces")
    return result


def inspect(arena=ARENA, oracle=ORACLE):
    _, rates = load_rates(arena, oracle)
    capacities = dict(topology(arena / SPEC).values())
    original = source_rows(arena / "traces" / TRACES["philly"][0])
    _, training = window(original, 0, 2000)
    seen = {"excluded_philly_prefix": ids(training)}
    details = {}
    for trace, (filename, start, n) in TRACES.items():
        path = arena / "traces" / filename
        source = source_rows(path)
        origin, arrivals = window(source, start, n)
        require(len(arrivals) == COUNTS[trace], "Unexpected number of jobs")
        seen[trace] = ids(arrivals)
        raw = [int(row["submission_time"]) for _, row in arrivals.values()]
        delayed, work, seconds, direct = [], [], [], 0
        cohorts, families, cards, gpus = Counter(), Counter(), Counter(), Counter()
        for t, row in arrivals.values():
            ideal = max(0, (int(row["submission_time"]) - origin - 1) // 300)
            require(t >= ideal, "Arrival moved to an earlier round")
            delayed.append(t - ideal)
            cohorts["warmup" if t < n // 4 else "middle" if t < n - n // 4 else "background"] += 1
            gpu, count = row["gpu_type"], int(row["num_gpu"])
            width = min(count, capacities[gpu])
            k = count // width
            speed, exact = rates[model(row)][f"{k}_{gpu}_{k}_n_{width}_d"]
            direct += int(exact)
            iters = int(row["num_iteration"]) // 5
            work.append(iters)
            seconds.append(iters * round(int(row["batch_size"]) / speed, 3))
            families[row["model_name"].split("__")[0]] += 1
            cards[count] += 1
            gpus[gpu] += 1
        details[trace] = dict(
            file=filename, sha256=digest(path), first_round=start, end_exclusive=start+n,
            origin_s=origin, local_middle=[n // 4, n - n // 4], cohorts=dict(cohorts),
            jobs=len(arrivals), first_alias=next(iter(arrivals)), last_alias=next(reversed(arrivals)),
            raw_id_set_sha256=hashlib.sha256("\n".join(sorted(seen[trace])).encode()).hexdigest(),
            inversions=sum(x > y for x, y in zip(raw, raw[1:])),
            jobs_delayed_by_reader=sum(v > 0 for v in delayed), max_delay_rounds=max(delayed),
            iteration_range=[min(work), max(work)], median_reference_seconds=median(seconds),
            template_model_families=dict(families), requested_gpus=dict(cards), requested_types=dict(gpus),
            direct_references=direct, native_fallback_references=len(arrivals)-direct)
    return dict(excluded_philly_jobs=len(seen["excluded_philly_prefix"]), traces=details,
                held_out_jobs=sum(len(seen[k]) for k in TRACES), shared_ids=overlap(seen))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arena", type=Path, default=ARENA)
    p.add_argument("--oracle", type=Path, default=ORACLE)
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    table = inspect(args.arena, args.oracle)
    write_json(args.out / "inputs.json", table)
    print(table["held_out_jobs"], "held-out jobs, no overlapping raw IDs")
