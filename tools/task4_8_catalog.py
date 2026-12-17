"""Audit Arena's symmetric PP/DP/MP estimates independently of the 4.7 scheduler.

Reconstruct the two Task 1 CSVs from the hash-pinned official pickles, compare
all fields, then derive a conservative one-to-one parallel-degree index.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from math import prod
from pathlib import Path
from statistics import median
from unittest.mock import patch

import inspect_prof_database as official

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/arena"
DEFAULT_ARENA = ROOT.parent / "hetero-arena/repos/arena"
BASE = ROOT / "results/task4_8/catalog"
TASK_MODELS = ("bert_760M_128", "moe_690M_256", "wide_resnet_500M_256")
CAPACITY = {"a100": 4, "a40": 2, "a10": 2, "v100": 16}  # Arena NODE_CAPACITY
MAX_ITERATION_S = 300  # Arena SCHEDULING_INTERVAL


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def text_hash(path):
    return sha256(path.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()


def render(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def read_inputs(arena):
    # The inspector checks SHA-256, a data-only opcode whitelist, and STOP at EOF
    # before loading any pickle. Never evaluate the raw per-run pkl files.
    with patch.object(official, "ARENA", arena):
        raw, detail = official.load_official(official.ESTIMATE_SOURCE)
        primary, opt_detail = official.load_official(official.PRIMARY)
        upstream, log_detail = official.load_official(official.OPTIMAL_SOURCE)
    require(primary["optimal"] == upstream, "Mismatch in the official optimal partition")
    estimates, missing = official.estimate_records(raw)
    optimal = official.primary_records(primary)
    files = {"pickle_sha256": {d["path"]: d["sha256"] for d in (detail, opt_detail, log_detail)},
             "text_sha256_lf": {"tools/task4_8_catalog.py": text_hash(Path(__file__)),
                                "tools/inspect_prof_database.py": text_hash(Path(official.__file__))}}
    for name, rows in (("arena_estimate_records.csv", estimates), ("optimal_records.csv", optimal)):
        path = DATA / name
        require(path.read_text(encoding="utf-8-sig") == render(rows), f"Source drift in {name}")
        files["text_sha256_lf"][f"data/arena/{name}"] = text_hash(path)
    return raw, estimates, optimal, missing, files


def usable(row):
    return row["status"] == "ok" and 0 < row["iteration_time_s"] <= MAX_ITERATION_S


def layout_id(row):
    return row["model_key"], row["device_key"]


def degree(row):
    return tuple(row["parallel_degrees"])


def expected_degrees(n):
    # Enumeration in runtime/jaxpr/crius_uniform_profile.py, not inferred performance.
    exponent = n.bit_length() - 1
    return {(2**p, 2**d, 2**(exponent - p - d))
            for p in range(exponent + 1) for d in range(exponent + 1 - p)}


def layout_audit(raw, estimates, optimal):
    groups = defaultdict(list)
    for row in estimates:
        groups[layout_id(row)].append(row)
    opt = {layout_id(row): row for row in optimal}
    layouts, kept, rejected = [], [], []
    for model, device in sorted((m, d) for m in raw for d in raw[m]):
        key = (model, device)
        rows, direct = groups[key], opt.get(key)
        # Empty/sentinel-only lists still have a real hardware key. Parse it
        # using the same schema without introducing a performance observation.
        prefix, gpu, hosts, _, local, _ = device.split("_")
        hosts, local = int(hosts), int(local)
        n = hosts * local
        expected = expected_degrees(n)
        counts = Counter(map(degree, rows))
        duplicate_keys = sum(f > 1 for f in counts.values())
        bad_label = int(prefix) != hosts
        bad_layout = gpu not in CAPACITY or local > CAPACITY[gpu] or min(hosts, local) <= 0
        bad_product = any(prod(k) != n or k not in expected for k in counts)
        invalid = [name for name, flag in (("duplicate_degrees", duplicate_keys > 0),
                                           ("device_prefix", bad_label), ("hardware", bad_layout),
                                           ("degree_product", bad_product)) if flag]
        values = raw[model][device]
        sentinel_positions = [k for k, v in enumerate(values) if v == -1]
        require(len(values) == len(rows) + len(sentinel_positions), key)
        valid = [r for r in rows if usable(r)]
        eligible = [] if invalid else valid
        winner = min(eligible, key=lambda r: (r["iteration_time_s"], degree(r)), default=None)
        scalar = direct["throughput_samples_per_s"] if direct and usable(direct) else None
        maximum = winner["throughput_samples_per_s"] if winner else None
        dp_rate = next((r["throughput_samples_per_s"] for r in eligible if degree(r) == (1, n, 1)), None)
        state = "eligible" if eligible else "|".join(invalid) or (
            "empty" if not values else "sentinel_only" if not rows else "no_usable_latency")
        common = dict(task_model=model in TASK_MODELS, strict_multi=len(eligible) >= 2,
                      strict_dp_available=dp_rate is not None, complete_degree_set=len(eligible) == len(expected),
                      optimal_direct=scalar is not None)
        layouts.append(dict(
            model_key=model, device_key=device, gpu_type=gpu, num_hosts=hosts,
            gpus_per_host=local, num_gpus=n, **common, state=state,
            raw_positions=len(values), sentinel_positions=sentinel_positions, raw_degree_rows=len(rows),
            distinct_degrees=len(counts), repeated_degree_keys=duplicate_keys,
            uniform_deg_count=len(expected), usable_rows=len(valid),
            usable_degrees=len(set(map(degree, valid))), strict_rows=len(eligible),
            fastest_degrees=winner["parallel_degrees"] if winner else None,
            fastest_index=winner["list_index"] if winner else None,
            fastest_estimate_samples_per_s=maximum, dp_estimate_samples_per_s=dp_rate,
            optimal_status=("absent" if not direct else "ok" if scalar else "unavailable"),
            optimal_samples_per_s=scalar, estimate_over_optimal=maximum / scalar if scalar and maximum else None))
        for row in rows:
            pp, dp, mp = degree(row)
            reasons = invalid.copy()
            if not usable(row):
                reasons.append("over_interval" if row["status"] == "ok" else row["status"])
            item = dict(row, pp=pp, dp=dp, mp=mp, **common,
                        degree_multiplicity=counts[degree(row)], exclusion="|".join(reasons))
            (rejected if reasons else kept).append(item)
    return layouts, kept, rejected


def coverage(rows):
    clean = [r for r in rows if r["strict_rows"]]
    overlap = [r for r in clean if r["optimal_direct"]]
    ratios = [r["estimate_over_optimal"] for r in overlap]
    variants = Counter((r["model_key"], r["gpu_type"], r["num_gpus"]) for r in clean)
    return dict(
        estimate_layout_keys=len(rows),
        degree_rows=sum(r["raw_degree_rows"] for r in rows),
        usable_rows=sum(r["usable_rows"] for r in rows),
        usable_layouts=sum(r["usable_degrees"] > 0 for r in rows),
        usable_multi_layouts=sum(r["usable_degrees"] > 1 for r in rows),
        strict_rows=sum(r["strict_rows"] for r in clean), strict_layouts=len(clean),
        strict_multi_layouts=sum(r["strict_multi"] for r in clean),
        strict_multi_rows=sum(r["strict_rows"] for r in clean if r["strict_multi"]),
        strict_multiple_placements=sum(v > 1 for v in variants.values()),
        strict_dp_layouts=sum(r["strict_dp_available"] for r in clean),
        strict_complete_layouts=sum(r["complete_degree_set"] for r in clean),
        overlap_layouts=len(overlap), overlap_rows=sum(r["strict_rows"] for r in overlap),
        overlap_multi_layouts=sum(r["strict_multi"] for r in overlap),
        overlap_multi_rows=sum(r["strict_rows"] for r in overlap if r["strict_multi"]),
        estimates_above_optimal=sum(value > 1 for value in ratios),
        estimate_over_optimal_median=median(ratios) if ratios else None,
        estimate_over_optimal_min=min(ratios, default=None), estimate_over_optimal_max=max(ratios, default=None))


def build(arena):
    raw, estimates, primary, missing, inputs = read_inputs(arena)
    layouts, kept, rejected = layout_audit(raw, estimates, primary)
    require(len({(*layout_id(r), *degree(r)) for r in kept}) == len(kept), "Non-unique strict key")
    require(sum(r["strict_rows"] for r in layouts) == len(kept), "Counts by layout")
    require(len(kept) + len(rejected) == len(estimates), "Estimate row partition")
    require(sum(len(r["sentinel_positions"]) for r in layouts) ==
            sum(m["sentinel_count"] for m in missing), "Sentinel audit")
    require(all(usable(r) and r["degree_multiplicity"] == 1 for r in kept), "Invalid strict row")
    require(all(r["exclusion"] for r in rejected), "Unexplained exclusion")
    scopes = {"all": layouts, "task_models": [r for r in layouts if r["task_model"]]}
    scopes.update({m: [r for r in layouts if r["model_key"] == m] for m in TASK_MODELS})
    matrix = []
    for scope, block in scopes.items():
        groups = defaultdict(list)
        for row in block:
            groups[row["gpu_type"], row["num_gpus"]].append(row)
        for (gpu, width), subset in sorted(groups.items()):
            matrix.append(dict(scope=scope, gpu_type=gpu, num_gpus=width, **coverage(subset)))
    tables = {"strict_candidates.csv": kept, "excluded_candidates.csv": rejected,
              "layouts.csv": layouts, "coverage.csv": matrix}
    artifacts = {name: render(rows) for name, rows in tables.items()}
    report = dict(
        inputs=inputs, task_models=TASK_MODELS, interval_s=MAX_ITERATION_S,
        layout_key=["model_key", "device_key"], degree_order=["PP", "DP", "MP"],
        estimate_model_keys=len(raw), original_status=Counter(r["status"] for r in estimates),
        empty_lists=sum(not r["raw_positions"] for r in layouts),
        over_interval=sum(r["status"] == "ok" and not usable(r) for r in estimates),
        layout_states=Counter(r["state"] for r in layouts),
        sentinel_entries=sum(m["sentinel_count"] for m in missing),
        repeated_degree_keys=sum(r["repeated_degree_keys"] for r in layouts),
        exclusion_combinations=Counter(r["exclusion"] for r in rejected),
        distinct_parallel_degrees=sorted(set(map(degree, estimates))),
        optimal_rows=len(primary), optimal_usable_rows=sum(map(usable, primary)),
        coverage={k: coverage(v) for k, v in scopes.items()},
        table_sha256_lf={name: sha256(contents.encode()).hexdigest() for name, contents in artifacts.items()})
    artifacts["summary.json"] = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    return artifacts, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, default=DEFAULT_ARENA)
    parser.add_argument("--out", type=Path, default=BASE)
    parser.add_argument("--check", action="store_true", help="Rebuild in memory and compare without writing")
    args = parser.parse_args()
    exports, report = build(args.arena)
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in exports.items():
        path = args.out / name
        if args.check:
            require(path.read_text(encoding="utf-8") == payload, f"Export mismatch: {name}")
        else:
            path.write_bytes(payload.encode("utf-8"))
    print("Checked" if args.check else "Wrote", len(exports), "files")
    print(json.dumps(report["coverage"]["task_models"], indent=2))


if __name__ == "__main__":
    main()
