"""Audit official Arena profile sources and export Task 2.5 offline analyses."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta
from hashlib import md5, sha256
import json
import math
from pathlib import Path
import pickle
import pickletools
from statistics import fmean, median
import struct
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import inspect_prof_database as arena_tools  # noqa: E402
from benchmark.analysis.aggregate import check_record, jsonl, mean_ci, summarize  # noqa: E402
from tools.task2_5_provenance import text_digest_matches  # noqa: E402

PIN = "87b09e9109158e351803a940ef089b75d581485a"
LONG = ROOT / "data/cpu_benchmark/long_window"
ARENA_DATA = ROOT / "data/arena"
SHORT_RESULTS = ROOT / "results/cpu_benchmark"
TUNING = "runtime/jaxpr/tuning_database/tuning_database.pkl"
GROUND = "runtime/jaxpr/prof_log/ground_truth"
DIAGNOSTIC = "runtime/jaxpr/prof_log/inspect_dp/wide_resnet_500M_256.pkl"
ARTIFACT = ROOT / "data/cpu_benchmark/replay/task2_5/arena-ae-eurosys.zip"
ZENODO = "https://zenodo.org/records/18870526"
ZENODO_MD5 = "b22802a9ef3b6343da442857c0fa2f81"
EXTRA = {
    TUNING: "883f023fb376a2f5654c69b63fba811f0218ef3bf5248c775354a6467d0563c2",
    f"{GROUND}/wide_resnet_1B_256.pkl": "ca029b5a3acd15248b2c9ce93db79a2ae739e344cd023b6f8ae0fbd09df27e28",
    f"{GROUND}/wide_resnet_500M_256.pkl": "7a1b5620202efe575be5cbeff1c53d55a809b9723f652da807277c10a5ef3a17",
    f"{GROUND}/wide_resnet_500M_512.pkl": "7a1b5620202efe575be5cbeff1c53d55a809b9723f652da807277c10a5ef3a17",
    DIAGNOSTIC: "2dc464cfd50118a68f7f0b89e1c20d8ec83c701faf9f4373ddb1e71fb328b128",
}
GPU_PATH = {"optimal": arena_tools.PRIMARY, "arena_estimate": arena_tools.ESTIMATE_SOURCE}
GPU_CLASS = {"optimal": "optimal_scalar", "arena_estimate": "estimate_parallel_degrees",
             "ground_truth": "ground_truth_parallel_degrees"}
TIMING_SOURCE = {"optimal": "upstream_alpa_selected_scalar", "arena_estimate": "upstream_estimated",
                 "ground_truth": "upstream_direct_gpu_profile"}
RHO = (0.7, 0.8, 0.9)
NODE_BUDGETS = (8, 24, 60)  # hypothetical CPU equivalents, not Arena hardware facts
MEMORY_FIELDS = ("process_tree_rss_mb", "peak_memory_mb", "peak_private_commit_mb", "end_tree_uss_mb", "prefetch_shared_buffer_mb")
CONFIG_FIELDS = ("config_id", "workload", "scenario", "affinity_kind", "cpu_cores", "num_workers",
                 "batch_size", "sequence_length", "prefetch_factor")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def verified_extra(arena, relative):
    data = (arena / relative).read_bytes()
    if sha256(data).hexdigest() != EXTRA[relative]:
        raise ValueError(f"Arena supplementary file hash differs: {relative}")
    ops = list(pickletools.genops(data))
    if ops[-1][2] != len(data) - 1 or ops[0][0].name != "PROTO":
        raise ValueError(f"Unexpected pickle boundaries: {relative}")
    metadata = {"path": relative, "bytes": len(data), "sha256": EXTRA[relative],
                "opcode_names": sorted({op.name for op, _, _ in ops})}
    if relative == DIAGNOSTIC:
        # Read only the unchanged, fixed diagnostic's layout strings and float32 payloads.
        # Its GLOBAL/REDUCE instructions are deliberately never executed.
        layouts = [arg for op, arg, _ in ops if op.name == "SHORT_BINUNICODE" and arg.endswith("_d")]
        payloads = [struct.unpack("<f", arg)[0] for op, arg, _ in ops if op.name == "SHORT_BINBYTES" and len(arg) == 4]
        if len(layouts) != 2 or len(payloads) != len(layouts):
            raise ValueError("Unexpected binary diagnostic fields")
        diagnostic = [{"target_layout_key": key, "local_batch": 256 // arena_tools.make_record(
                       "wide_resnet_500M_256", key, seconds, "inspect_dp")["num_gpus"],
                       "actual_num_gpus": 1, "iteration_time_s": seconds,
                       "evidence": "upstream_single_gpu_oom_diagnostic"}
                      for key, seconds in zip(layouts, payloads, strict=True)]
        return diagnostic, metadata
    if set(metadata["opcode_names"]) - (arena_tools.DATA_OPCODES | {"TUPLE2"}):
        raise ValueError(f"Unexpected pickle opcode: {relative}")
    return pickle.loads(data), metadata


def check_csv(path, expected):
    with path.open(encoding="utf-8", newline="") as file:
        source = list(csv.DictReader(file))
    csv_style = lambda value: "" if value is None else str(value)
    export = [{key: csv_style(value) for key, value in row.items()} for row in expected]
    if source != export:
        raise ValueError(f"Task 1 export does not match recomputed official records: {path.name}")


def verify_log_layouts(arena, optimal, estimate):
    """Reconcile per-model Wide-ResNet logs against the two combined files."""
    root = "runtime/jaxpr/prof_log/"
    prefixes = {"optimal_raw_shards": root + "optimal/raw_data/",
                "estimate_raw_shards": root + "estimate_all/raw_data/",
                "estimate_top_level_snapshots": root + "estimate_all/"}
    combined = {"optimal_raw_shards": optimal, "estimate_raw_shards": estimate,
                "estimate_top_level_snapshots": estimate}
    listing = subprocess.check_output(["git", "-C", str(arena), "ls-tree", "-r", "-z", PIN, root])
    picked = []
    for line in filter(None, listing.decode().split("\0")):
        metadata, address = line.split("\t", 1)
        model = Path(address).stem
        if model.startswith("wide_resnet_") and address.endswith(".pkl"):
            family = next((k for k, pre in prefixes.items() if address.startswith(pre)), None)
            if family:
                mode, kind, oid = metadata.split()
                if mode != "100644" or kind != "blob":
                    raise ValueError(f"Expected an ordinary Git blob at {address}")
                picked.append((family, address, model, oid))
    # Read the official Git objects directly, so working-copy changes are not trusted.
    data = subprocess.check_output(["git", "-C", str(arena), "cat-file", "--batch"],
                                   input=b"".join(oid.encode() + b"\n" for _, _, _, oid in picked))
    offset, proof = 0, {}
    for family, address, model, oid in picked:
        end = data.index(b"\n", offset)
        actual_oid, kind, size = data[offset:end].decode().split()
        if (actual_oid, kind) != (oid, "blob"):
            raise ValueError(f"Unexpected Git object for {address}")
        size = int(size)
        blob = data[end+1:end+1+size]
        offset = end+2+size
        ops = list(pickletools.genops(blob))
        if (ops[0][0].name != "PROTO" or ops[-1][2] != size-1 or
                {op.name for op, _, _ in ops} - arena_tools.DATA_OPCODES):
            raise ValueError(f"Unexpected pickle structure at {address}")
        local = pickle.loads(blob)
        for layout, value in local.items():
            expected = combined[family].get(model, {})
            # repr compares scalar/list/tuple structures and keeps nonfinite values stable.
            if layout not in expected or repr(value) != repr(expected[layout]):
                raise ValueError(f"Unreconciled timing for {model}/{layout} at {address}")
        entry = proof.setdefault(family, {"files": [], "keys": set(), "layout_records": 0})
        entry["files"].append({"path": address, "git_blob": oid, "sha256": sha256(blob).hexdigest()})
        entry["keys"].update((model, layout) for layout in local)
        entry["layout_records"] += len(local)
    if offset != len(data) or set(proof) != set(prefixes):
        raise ValueError("Raw-shard inventory is incomplete")
    for family, entry in proof.items():
        expected = {(model, layout) for model, layouts in combined[family].items()
                    if model.startswith("wide_resnet_") for layout in layouts}
        if family.endswith("_raw_shards") and entry["keys"] != expected:
            raise ValueError(f"The combined database contains unmatched layout keys for {family}")
        entry["distinct_layout_keys"] = len(entry.pop("keys"))
        entry["files_count"] = len(entry["files"])
    return proof


def gpu_inventory(arena):
    commit = subprocess.check_output(["git", "-C", str(arena), "rev-parse", "HEAD"], text=True).strip()
    if commit != PIN:
        raise ValueError(f"Expected official Arena commit {PIN}")
    arena_tools.ARENA = arena
    main, mi = arena_tools.load_official(arena_tools.PRIMARY)
    optimal, oi = arena_tools.load_official(arena_tools.OPTIMAL_SOURCE)
    estimate, ei = arena_tools.load_official(arena_tools.ESTIMATE_SOURCE)
    if main["optimal"] != optimal:
        raise ValueError("Official scalar partition differs from its source")
    raw_layouts = verify_log_layouts(arena, optimal, estimate)
    primary = arena_tools.primary_records(main)
    estimates, sentinels = arena_tools.estimate_records(estimate)
    # Reconcile all models in the immutable Task 1 export before filtering Wide-ResNet.
    check_csv(ARENA_DATA / "optimal_records.csv", primary)
    check_csv(ARENA_DATA / "arena_estimate_records.csv", estimates)
    old = read(ARENA_DATA / "prof_database_inspection.json")
    if any(old[k] != v for k, v in json.loads(json.dumps(arena_tools.summarize(main, primary, estimate, estimates, sentinels))).items()):
        raise ValueError("Task 1 inspection JSON does not match the recomputed structural audit")
    supplementary, ground, empty, diagnostic = {}, [], [], []
    for relative in EXTRA:
        records, metadata = verified_extra(arena, relative)
        supplementary[relative] = metadata
        if relative.startswith(GROUND):
            for device, values in records.items():
                if not values:
                    empty.append({"file": relative, "device_key": device})
                for i, (degrees, seconds) in enumerate(values):
                    row = arena_tools.make_record(Path(relative).stem, device, seconds, "ground_truth", degrees)
                    row.update(list_index=i, source_file=relative)
                    if math.prod(degrees) != row["num_gpus"]:
                        raise ValueError("Ground truth degree product differs from GPU count")
                    ground.append(row)
        elif relative == TUNING:
            if set(records) != {"plan_set", "selected_cell_num_stages"}:
                raise ValueError("Tuning database keys changed")
            tuning = records
        elif relative == DIAGNOSTIC:
            diagnostic = records
    rows = [r for r in primary + estimates + ground if r["model_name"] == "wide_resnet"]
    for r in rows:
        source = r["source"]
        r["source_file"] = r.get("source_file") or GPU_PATH[source]
        r["record_id"] = f"{source}/{r['model_key']}/{r['device_key']}/{r.get('list_index', '')}"
        r["record_class"] = GPU_CLASS[source]
        r["gpu_time_provenance"] = TIMING_SOURCE[source]
        r["valid_numeric"] = r["throughput_samples_per_s"] is not None
        r["within_arena_300s_filter"] = bool(r["valid_numeric"] and r["iteration_time_s"] <= 300)
        r["native_exact_optimal_hit"] = source == "optimal" and r["within_arena_300s_filter"]
    if len({r["record_id"] for r in rows}) != len(rows):
        raise ValueError("GPU provenance IDs must be unique")
    summary = {"evidence": "derived", "arena_commit": commit,
               "primary_git_blob": subprocess.check_output(["git", "-C", str(arena), "rev-parse",
                                                             f"HEAD:{arena_tools.PRIMARY}"], text=True).strip(),
               "primary_files": [mi, oi, ei], "csv_and_inspection_verified": True,
               "arena_model_key_families": sorted({r["model_name"] for r in primary + estimates}),
               "all_optimal_keys": len(primary), "all_estimate_rows_without_sentinels": len(estimates),
               "wide_resnet_raw_shard_reconciliation": raw_layouts,
               "wide_resnet_sentinels_and_empty_keys": [r for r in sentinels if r["model_key"].startswith("wide_resnet_")],
               "supplementary_files": supplementary, "ground_truth_empty_keys": empty,
               "single_gpu_oom_diagnostics_excluded_from_global_demand": diagnostic,
               "tuning": {"plan_keys": len(tuning["plan_set"]), "candidate_entries": sum(len(v) for v in tuning["plan_set"].values()),
                          "selected_cell_keys": len(tuning["selected_cell_num_stages"]),
                          "complete_linked_performance_rows": 0, "metadata": tuning},
               "record_counts": {s: {"rows": len(items := [r for r in rows if r["source"] == s]),
                                     "finite_positive": sum(r["valid_numeric"] for r in items),
                                     "within_300s": sum(r["within_arena_300s_filter"] for r in items),
                                     "status": dict(Counter(r["status"] for r in items))} for s in GPU_CLASS}}
    return rows, summary


def verify_archive(path):
    source = path.read_bytes()
    if md5(source, usedforsecurity=False).hexdigest() != ZENODO_MD5:
        raise ValueError("The official Zenodo bundle checksum does not match")
    with zipfile.ZipFile(path) as bundle:
        files = [i.filename for i in bundle.infolist() if not i.is_dir() and i.filename.startswith("arena-ae-eurosys/")]
        all_profiles = {**arena_tools.SHA256, **EXTRA}
        observed = {}
        for name, expected in all_profiles.items():
            address = "arena-ae-eurosys/" + name
            if address not in files:
                observed[name] = {"present_in_archive": False, "sha256": None, "match_git": None}
                continue
            value = sha256(bundle.read(address)).hexdigest()
            observed[name] = {"present_in_archive": True, "sha256": value, "match_git": value == expected}
        return {"evidence": "derived", "official_record": ZENODO, "bytes": len(source), "md5": ZENODO_MD5,
                "sha256": sha256(source).hexdigest(), "files_excluding_platform_metadata": len(files),
                "gpt_named_files": sorted(n for n in files if "gpt" in n.lower()),
                "profile_hash_checks": observed}


def descriptive(values):
    xs = [v for v in values if v is not None]
    return mean_ci(xs)


def relative(new, old):
    return 100 * (new / old - 1) if old else None


def linear_slope(points):
    if len(points) < 3:
        return None
    xt, yt = fmean(x for x, _ in points), fmean(y for _, y in points)
    denom = sum((x - xt) ** 2 for x, _ in points)
    return sum((x - xt) * (y - yt) for x, y in points) / denom if denom else None


def window_stats(raw, samples, platform_samples, corpus_size):
    # Sampler seconds start just before formal measurement, not before warmup.
    memory = {}
    for field in ("process_tree_rss_mb", "private_commit_mb"):
        series = [(s["seconds_since_start"], s[field]) for s in raw["memory_samples"] if s[field] is not None]
        if series:
            duration = series[-1][0]
            first = [m for t, m in series if t <= 10]
            last = [m for t, m in series if t >= duration - 10]
            memory[field] = {"first_10s_mean": fmean(first), "last_10s_mean": fmean(last),
                             "last_minus_first_mb": fmean(last) - fmean(first),
                             "slope_mb_per_min": 60 * linear_slope(series) if len(series) > 2 else None}
    start = datetime.fromisoformat(raw["timestamp"]) + timedelta(seconds=raw["startup_seconds"] + raw["warmup_actual_seconds"])
    end = start + timedelta(seconds=raw["wall_time_seconds"])
    formal = [s for s in samples if start <= datetime.fromisoformat(s["utc"]) <= end]
    platform = [s for s in platform_samples if start <= datetime.fromisoformat(s["timestamp_utc"]) <= end]
    frequency = [p["current_mhz"] for s in formal for p in s.get("frequency_by_cpu", []) if p["current_mhz"] > 0]
    zone_k = [z["Temperature"] for s in platform for z in s.get("thermal_zones", []) if z.get("Temperature")]
    perf = [cpu for s in platform for cpu in s.get("processor_information", [])
            if cpu["Name"] in {f"0,{i}" for i in raw["cpu_affinity"]}]
    passive = [z["PercentPassiveLimit"] for s in platform for z in s.get("thermal_zones", [])
               if z.get("PercentPassiveLimit") is not None]
    throttle = sorted({z["ThrottleReasons"] for s in platform for z in s.get("thermal_zones", [])
                       if z.get("ThrottleReasons") is not None})
    count = raw["processed_samples"] if raw["workload"] == "wide_resnet" else raw["processed_tokens"]
    return {"run_id": raw["run_id"], "memory": memory, "formal_telemetry_samples": len(formal),
            "ac_line": sorted({s["ac_line"] for s in formal if "ac_line" in s}),
            "frequency_mhz": {"min": min(frequency), "median": median(frequency), "max": max(frequency)} if frequency else None,
            "reported_mhz_limits": sorted({p["mhz_limit"] for s in formal for p in s.get("frequency_by_cpu", [])}),
            "system_telemetry_samples": len(platform), "thermal_zone_kelvin_min": min(zone_k, default=None),
            "thermal_zone_kelvin_max": max(zone_k, default=None), "thermal_zone_passive_limit_min": min(passive, default=None),
            "thermal_zone_throttle_reason_codes": throttle,
            "processor_limit_percent_min": min((p["PercentPerformanceLimit"] for p in perf
                                                if p["PercentPerformanceLimit"] is not None), default=None),
            "processor_limit_flag_codes": sorted({p["PerformanceLimitFlags"] for p in perf
                                                   if p["PerformanceLimitFlags"] is not None}),
            "corpus_equivalent_passes": count / corpus_size}


def long_vs_short(short, directory):
    plan = read(directory / "plan.json")
    by_id = {r["run_id"]: r for r in plan["runs"]}
    trials = list(jsonl(directory / "trials.jsonl"))
    if len(trials) != 18 or {r["run_id"] for r in trials} != set(by_id):
        raise ValueError("Require all 18 unique long-window trials before publishing estimates")
    if not text_digest_matches(SHORT_RESULTS / "plan.json", plan["short_window_plan_sha256"]):
        raise ValueError("Long-window plan refers to a different short-window baseline")
    fixed_host_fields = ("cpu_model", "physical_cores", "logical_threads", "physical_cpu_groups", "os",
                         "software_versions", "python_implementation")
    differing = [key for key in fixed_host_fields if plan["host"][key] != short["machine"][key]]
    if differing or plan["datasets"] != short["datasets"] or plan["implementation_commit"] != short["implementation_commit"]:
        raise ValueError(f"Incompatible short/long measurement provenance (differing host fields: {differing})")
    events = list(jsonl(directory / "events.jsonl"))
    successes = [r for r in events if r["exit_code"] == 0]
    if len(successes) != 18 or {r["run_id"] for r in successes} != set(by_id):
        raise ValueError("Long-window event log must contain exactly one success record per trial")
    ordered = sorted(events, key=lambda r: datetime.fromisoformat(r["start_utc"]))
    if any(datetime.fromisoformat(a["completed_utc"]) > datetime.fromisoformat(b["start_utc"])
           for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Long-window benchmark subprocesses overlapped")
    short_by_id = {c["config_id"]: c for c in short["configs"]}
    telemetry = defaultdict(list)
    for row in jsonl(directory / "telemetry.jsonl"):
        telemetry[row["run_id"]].append(row)
    sys_samples = [r for r in jsonl(directory / "system_telemetry.jsonl") if r.get("timestamp_utc")]
    details, by_config = [], defaultdict(list)
    for r in trials:
        check_record({**r, "profile": "formal"}, by_id[r["run_id"]], plan)
        assert r["profile"] == "long_window" and r["evidence"] == "measured"
        dataset = plan["datasets"][r["workload"]]
        size = dataset["source_records"] if r["workload"] == "wide_resnet" else dataset["corpus_tokens_including_eot"]
        details.append(window_stats(r, telemetry[r["run_id"]], sys_samples, size))
        by_config[r["config_id"]].append(r)
    groups = []
    for config, rows in sorted(by_config.items()):
        assert len(rows) == 3 and short_by_id[config]["n"] == 5 and short_by_id[config]["eligible"]
        comparison = {}
        for metric in ("samples_per_second", "tokens_per_second", "cpu_seconds_per_sample", "cpu_seconds_per_token",
                       "cpu_utilization_pct", "host_other_cpu_cores_avg", "min_host_available_mb", "wall_time_seconds",
                       "warmup_actual_seconds", "processed_samples", "processed_tokens", *MEMORY_FIELDS):
            brief = short_by_id[config]["stats"][metric]
            sustained = descriptive([r[metric] for r in rows])
            comparison[metric] = {"short": brief, "long": sustained,
                                  "change_pct": relative(sustained["mean"], brief["mean"]) if brief and sustained else None,
                                  "long_cv_pct": 100 * sustained["sd"] / sustained["mean"]
                                  if sustained and sustained["mean"] and sustained["sd"] is not None else None}
        groups.append({**{k: rows[0][k] for k in CONFIG_FIELDS},
                       "short_run_ids": short_by_id[config]["run_ids"], "long_run_ids": [r["run_id"] for r in rows],
                       "comparison": comparison})
    return {"evidence": "derived", "long_runs": len(trials), "long_configs": len(groups), "serial_execution_verified": True,
            "failed_attempts": sum(r["exit_code"] != 0 for r in events), "host": plan["host"],
            "first_utc": events[0]["start_utc"], "last_utc": events[-1]["completed_utc"],
            "system_probe_samples": len(sys_samples), "configurations": groups, "trial_diagnostics": details}, by_config


def compute_demand(rows, profiles):
    output = []
    for r in rows:
        for p in profiles:
            valid = r["valid_numeric"]
            cost = p["cost"]["mean"]
            g = r["throughput_samples_per_s"]
            if valid and not math.isclose(g, r["batch_size"] / r["iteration_time_s"], rel_tol=1e-14):
                raise ValueError("Throughput must be global batch divided by iteration time")
            count = g * cost if valid else None
            d = {k: r.get(k) for k in ("record_id", "record_class", "source", "source_file", "gpu_time_provenance", "model_key",
                                      "param_num", "device_key", "gpu_type", "num_gpus", "num_hosts", "gpus_per_host",
                                      "list_index", "iteration_time_s", "status", "valid_numeric",
                                      "within_arena_300s_filter", "native_exact_optimal_hit")}
            d.update(global_batch_size=r["batch_size"], parallel_degrees=json.dumps(r["parallel_degrees"]) if r["parallel_degrees"] else None,
                     complete_ap_plan_id=None, throughput_gpu_samples_s=g, throughput_gpu_evidence="derived" if valid else None,
                     cpu_profile_id=p["id"], cpu_profile_window=p["window"], cpu_profile_repeats=p["cost"]["n"],
                     cpu_profile_batch=64, cpu_profile_prefetch=2, cpu_profile_num_workers=p["workers"],
                     cpu_profile_affinity_cores=p["cpu_cores"], cpu_profile_samples_s=p["capacity"],
                     cpu_profile_min_trial_samples_s=p["capacity_min"],
                     cpu_seconds_per_sample=cost, cpu_seconds_per_sample_ci95_lower=p["cost"]["ci95_low"],
                     cpu_seconds_per_sample_ci95_upper=p["cost"]["ci95_high"],
                     cpu_cost_evidence="measured", estimate_evidence="illustrative" if valid else None,
                     prediction_method="cpu_seconds_per_sample_times_gpu_throughput" if valid else None,
                     calibration_state="representative_96px_jpeg_not_exact_224px_arena",
                     required_core_equivalents=count,
                     required_core_equivalents_if_uniform_per_node=count/r["num_hosts"] if valid else None,
                     required_core_equivalents_if_single_ingest_node=count,
                     feed_margin_vs_measured_loader=p["capacity"]/g if valid else None,
                     feed_margin_vs_slowest_trial=p["capacity_min"]/g if valid else None,
                     illustrative_loader_throughput_shortfall=p["capacity"] < g if valid else None,
                     actual_node_cpu_capacity=None, actual_node_cpu_fraction=None, actual_cpu_bottleneck=None)
            for rho in RHO:
                label = str(round(rho * 100))
                allocation = count / rho if valid else None
                d[f"job_cores_rho{label}"] = allocation
                d[f"node_cores_if_uniform_rho{label}"] = allocation/r["num_hosts"] if valid else None
                d[f"node_cores_if_single_ingest_rho{label}"] = allocation
                for n in NODE_BUDGETS:
                    d[f"node_pct_uniform_rho{label}_budget{n}"] = 100*allocation/r["num_hosts"]/n if valid else None
                    d[f"node_pct_single_ingest_rho{label}_budget{n}"] = 100*allocation/n if valid else None
            output.append(d)
    return output


def memory_csv(short, comp):
    result = []
    for window, groups in (("short_0.75s_1.5s", short["configs"]), ("long_30s_60s", comp["configurations"])):
        for c in groups:
            if "eligible" in c and not c["eligible"]:
                continue
            stats = c["stats"] if window.startswith("short") else {k: v["long"] for k, v in c["comparison"].items()}
            r = {k: c[k] for k in CONFIG_FIELDS}
            r.update(window=window, evidence="measured", trial_count=stats["process_tree_rss_mb"]["n"],
                     run_ids="|".join(c.get("run_ids", c.get("long_run_ids", []))),
                     memory_measurement_scope="one_cpu_pipeline_process_tree", node_mapping_evidence="illustrative",
                     arena_reading_ranks_per_node=None, arena_independent_loaders_per_node=None,
                     arena_workers_per_loader=None, arena_prefetch_rings_per_node=None, arena_host_ram_budget_mb=None,
                     arena_node_loader_memory_mb=None, arena_node_feasible=None)
            for field in MEMORY_FIELDS:
                for measure in ("mean", "max", "ci95_low", "ci95_high"):
                    r[f"{field}_{measure}"] = stats[field][measure] if stats.get(field) else None
            result.append(r)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_arena = next((p for p in (ROOT/"repos/arena", ROOT.parent/"hetero-arena/repos/arena")
                          if (p / arena_tools.PRIMARY).is_file()), ROOT/"repos/arena")
    parser.add_argument("--arena", type=Path, default=default_arena)
    parser.add_argument("--long", type=Path, default=LONG)
    parser.add_argument("--artifact-zip", type=Path, default=ARTIFACT)
    parser.add_argument("--gpu-only", action="store_true", help="Verify GPU sources before CPU recordings are complete")
    args = parser.parse_args()
    gpu, inventory = gpu_inventory(args.arena)
    if args.artifact_zip.is_file():
        inventory["zenodo_archive"] = verify_archive(args.artifact_zip)
    if args.gpu_only:
        print(json.dumps(inventory["record_counts"], indent=2))
        return
    short, samples = summarize(SHORT_RESULTS)
    if len(samples) != 1645 or short["coverage"]["eligible_configs"] != 329:
        raise ValueError("Task 2 baseline is incomplete")
    comp, by_config = long_vs_short(short, args.long)
    profiles = [{"id": c["config_id"], "window": t, "cpu_cores": c["cpu_cores"], "workers": c["num_workers"],
                 "cost": c["comparison"]["cpu_seconds_per_sample"][t],
                 "capacity": c["comparison"]["samples_per_second"][t]["mean"],
                 "capacity_min": c["comparison"]["samples_per_second"][t]["min"]}
                for c in comp["configurations"] if c["workload"] == "wide_resnet" for t in ("short", "long")]
    demands = compute_demand(gpu, profiles)
    mem = memory_csv(short, comp)
    write_csv(ARENA_DATA / "cpu_demand_estimates.csv", demands)
    write_csv(ARENA_DATA / "memory_demand_estimates.csv", mem)
    dump(ARENA_DATA / "task2_5_gpu_inventory.json", inventory)
    dump(args.long / "comparison.json", comp)
    print(f"{len(gpu)} GPU records, {len(demands)} CPU demand rows, {len(mem)} measured memory rows, {sum(map(len, by_config.values()))} long runs")


if __name__ == "__main__":
    main()
