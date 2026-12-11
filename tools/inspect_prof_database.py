"""Inspect the pinned Arena EuroSys artifact data with the Python standard library."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import pickletools
import re

ROOT = Path(__file__).resolve().parents[1]
ARENA = ROOT / "repos" / "arena"
PRIMARY = "database/prof_database.pkl"
OPTIMAL_SOURCE = "runtime/jaxpr/prof_log/optimal/prof_database_opt.pkl"
ESTIMATE_SOURCE = "runtime/jaxpr/prof_log/estimate_all/prof_database_est.pkl"
SHA256 = {
    PRIMARY: "1fa77d5df09f0d4201d496fd7ced21e28ca9e93bfa0dfa246bd07a0ddf4e3e88",
    OPTIMAL_SOURCE: "9483b4baa739adca9b1676af6c78482d89c67ef8f6c5bc37d7e594fdb90fbece",
    ESTIMATE_SOURCE: "1ab2b4067b52f246d1afd6b9b139993e02b4bae22362244f5019429a19cd43da",
}
DATA_OPCODES = set("PROTO FRAME EMPTY_DICT MEMOIZE SHORT_BINUNICODE MARK BINFLOAT "
                   "SETITEMS SETITEM STOP EMPTY_LIST BININT BININT1 TUPLE3 TUPLE APPENDS APPEND".split())


def load_official(relative_path):
    """Only deserialize known files from this checkout or identical official bytes."""
    data = (ARENA / relative_path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != SHA256[relative_path]:
        raise ValueError(f"SHA-256 mismatch for {relative_path}. Refusing deserialization.")
    ops = list(pickletools.genops(data))
    if ops[0][0].name != "PROTO" or ops[-1][2] != len(data) - 1:
        raise ValueError(f"Unexpected pickle protocol header or trailing bytes: {relative_path}")
    opcode_counts = Counter(op.name for op, _, _ in ops)
    if opcode_counts.keys() - DATA_OPCODES:
        raise ValueError(f"Unexpected pickle opcodes in {relative_path}: {opcode_counts.keys() - DATA_OPCODES}")
    return pickle.loads(data), {"path": relative_path, "bytes": len(data), "sha256": sha,
                                "pickle_protocol": ops[0][1], "opcodes": dict(opcode_counts)}


def make_record(model_key, device_key, seconds, source, plan=None, *, components=None, list_index=None):
    model, param_num, batch = model_key.rsplit("_", 2)
    device_match = re.fullmatch(r"(\d+)_([a-z0-9]+)_(\d+)_n_(\d+)_d", device_key)
    if not device_match:
        raise ValueError(f"Unexpected hardware key: {device_key}")
    prefix, gpu_type, hosts, per_host = device_match.groups()
    valid = math.isfinite(seconds) and seconds > 0
    row = {"model_key": model_key, "model_name": model, "param_num": param_num, "batch_size": int(batch),
           "device_key": device_key, "device_name": f"{prefix}_{gpu_type}", "gpu_type": gpu_type,
           "num_hosts": int(hosts), "gpus_per_host": int(per_host), "num_gpus": int(hosts) * int(per_host),
           "source": source, "parallel_degrees": list(plan) if plan is not None else None,
           "iteration_time_s": seconds if math.isfinite(seconds) else None,
           "throughput_samples_per_s": int(batch) / seconds if valid else None,
           "status": "ok" if valid else ("nonpositive" if math.isfinite(seconds) else str(seconds))}
    if components is not None:
        for field, value in zip(("comp_time_s", "intra_stage_comm_time_s", "inter_stages_comm_time_s"), components):
            row[field] = value if math.isfinite(value) else None
        row["list_index"] = list_index
    return row


def primary_records(data):
    if type(data) is not dict or set(data) != {"optimal"} or type(data["optimal"]) is not dict:
        raise ValueError("Expected the verified artifact's optimal-only dictionary")
    rows = []
    for model_key, configurations in sorted(data["optimal"].items()):
        if type(configurations) is not dict:
            raise TypeError(f"Expected dictionary for {model_key}")
        for device_key, seconds in sorted(configurations.items()):
            if type(seconds) is not float or not math.isfinite(seconds):
                raise TypeError(f"Unexpected leaf for {model_key}/{device_key}")
            rows.append(make_record(model_key, device_key, seconds, "optimal"))
    return rows


def estimate_records(data):
    rows, sentinel_keys = [], []
    for model_key, configurations in sorted(data.items()):
        for device_key, candidates in sorted(configurations.items()):
            if not isinstance(candidates, list):
                raise TypeError(f"Unexpected estimate list for {model_key}/{device_key}")
            missing = 0
            for i, candidate in enumerate(candidates):
                if type(candidate) is int and candidate == -1:
                    missing += 1
                    continue
                degree, comp, intra, inter, iteration = candidate
                if (not isinstance(degree, tuple) or len(degree) != 3 or
                        not all(type(n) is int and n > 0 for n in degree) or
                        not all(type(v) is float for v in (comp, intra, inter, iteration))):
                    raise ValueError(f"Unexpected estimate for {model_key}/{device_key}/{i}")
                row = make_record(model_key, device_key, iteration, "arena_estimate", degree,
                                  components=(comp, intra, inter), list_index=i)
                if math.prod(degree) != row["num_gpus"]:
                    raise ValueError(f"Parallel degrees do not match GPU count for {model_key}/{device_key}/{i}")
                rows.append(row)
            if missing or not candidates:
                sentinel_keys.append({"model_key": model_key, "device_key": device_key,
                                      "sentinel_count": missing, "empty_list": not candidates})
    return rows, sentinel_keys


def summarize(data, rows, estimate, estimate_rows, sentinels):
    devices = sorted({row["device_key"] for row in rows})
    models = sorted(data["optimal"])
    families = sorted({row["model_name"] for row in rows})
    missing = {model: sorted(set(devices) - configs.keys()) for model, configs in sorted(data["optimal"].items())}
    nonpositive = [row for row in rows if row["throughput_samples_per_s"] is None]
    above_300 = [row for row in rows if row["iteration_time_s"] > 300]
    plan_keys = Counter((r["model_key"], r["device_key"], tuple(r["parallel_degrees"])) for r in estimate_rows)
    return {
        "type_by_level": {"root": "dict", "root_key": "str", "level_1_value": "dict", "model_key": "str",
                          "level_2_value": "dict", "device_key": "str", "profile_value": "float (seconds)"},
        "root_keys": list(data), "all_keys": {k: {m: sorted(v) for m, v in sorted(ns.items())}
                                              for k, ns in data.items()},
        "field_availability": {"model": "encoded", "parameters": "encoded", "global_batch_size": "encoded",
                               "gpu_type": "encoded", "gpu_count": "hosts * devices_per_host", "parallel_plan": None,
                               "iteration_time": "float in seconds", "throughput": "derived samples/second"},
        "sample_records": [next(r for r in rows if r["model_name"] == family) for family in families],
        "model_key_count": len(models), "device_key_count": len(devices), "all_device_keys": devices,
        "record_count": len(rows), "record_count_by_family": dict(Counter(r["model_name"] for r in rows)),
        "model_configs_by_family": {f: sorted(m for m in models if m.rsplit("_", 2)[0] == f) for f in families},
        "batch_sizes": sorted({r["batch_size"] for r in rows}),
        "raw_counts_by_gpu_type_and_count": {gpu: dict(sorted(Counter(r["num_gpus"] for r in rows
                                            if r["gpu_type"] == gpu).items())) for gpu in sorted({r["gpu_type"] for r in rows})},
        "coverage_over_observed_model_keys_x_device_keys": {
            "denominator": len(models) * len(devices), "absent": sum(map(len, missing.values())),
            "missing_by_model_key": missing, "nonpositive_count": len(nonpositive), "nonpositive_rows": nonpositive,
            "positive_count": len(rows) - len(nonpositive), "above_300_s_rows": above_300},
        "supplemental_estimates": {
            "model_key_count": len(estimate), "device_configuration_count": sum(map(len, estimate.values())),
            "record_count": len(estimate_rows), "sentinel_entries": sum(key["sentinel_count"] for key in sentinels),
            "record_count_by_status": dict(Counter(r["status"] for r in estimate_rows)),
            "sentinel_device_keys": sentinels, "gpu_types": sorted({r["gpu_type"] for r in estimate_rows}),
            "gpu_counts": sorted({r["num_gpus"] for r in estimate_rows}),
            "parallel_degrees": sorted({tuple(r["parallel_degrees"]) for r in estimate_rows}),
            "distinct_model_device_degree_keys": len(plan_keys),
            "nonunique_model_device_degree_keys": sum(n > 1 for n in plan_keys.values()),
            "device_names_with_mismatched_prefix": sorted({r["device_key"] for r in estimate_rows
                                                           if int(r["device_name"].split('_')[0]) != r["num_hosts"]})},
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Write JSON and CSV under data/arena")
    args = parser.parse_args()
    data, primary_info = load_official(PRIMARY)
    optimal, optimal_info = load_official(OPTIMAL_SOURCE)
    estimate, estimate_info = load_official(ESTIMATE_SOURCE)
    rows = primary_records(data)
    estimates, sentinels = estimate_records(estimate)
    report = summarize(data, rows, estimate, estimates, sentinels)
    report.update(files=[primary_info, optimal_info, estimate_info],
                  primary_optimal_equals_upstream_optimal_log=data["optimal"] == optimal)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.export:
        directory = ROOT / "data" / "arena"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "prof_database_inspection.json").write_text(rendered, encoding="utf-8")
        write_csv(directory / "optimal_records.csv", rows)
        write_csv(directory / "arena_estimate_records.csv", estimates)
    print(rendered, end="")


if __name__ == "__main__":
    main()
