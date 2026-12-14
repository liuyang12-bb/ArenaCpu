"""Extract public Synergy simulator profiles and build paired Arena trace inputs."""

import argparse
import ast
from collections import Counter
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random
import subprocess
from uuid import NAMESPACE_URL, uuid5

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/arena/task2_8"
ARENA = ROOT / "repos/arena"
TRACE = Path("traces/simulate_trace_philly.csv")
SYNERGY_URL = "https://github.com/msr-fiddle/synergy"
VARIANT = "imagenet"
GPU_LAYOUT = "1_v100_1_n_1_d"
MODELS = {"resnet18": ("res18", "resnet18"),
          "resnet50": ("res50", "resnet50"),
          "shufflenet": ("shufflenet", "shufflenet_v2_x0_5")}


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def require_checkout(path, commit):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], encoding="utf-8").strip()

    if (Path(git("rev-parse", "--show-toplevel")).resolve() != path.resolve()
            or git("rev-parse", "HEAD") != commit or git("status", "--porcelain")):
        raise ValueError(f"Expected a clean checkout of {commit} at {path}")


def source_assignments(path, class_name, method):
    """Read the fixture as literals rather than import or execute its Python."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    fn, = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method]
    fields = {}
    for statement in fn.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                fields[target.attr] = statement.value
    return fields


def extract_profiles(synergy, commit):
    job = Path("simulator/jobs/job.py")
    assignments = source_assignments(synergy / job, "Job", "__init__")
    cpu, ram = [list(ast.literal_eval(assignments[k]).values()) for k in ("cpu_val", "mem_val")]
    if cpu != [1, 2, 3, 4, 5, 6, 9, 12, 24] or ram != [20.83, 62.5, 125, 187.5, 250]:
        raise ValueError("Unexpected Synergy resource axes")
    profiles = {}
    for family, (upstream, architecture) in MODELS.items():
        cls = f"{upstream}_1"
        source = Path(f"simulator/models/{cls}.py")
        fields = source_assignments(synergy / source, cls, "update_stats")
        value = fields["tput"]
        if ast.unparse(value.func) != "np.array" or len(value.args) != 1:
            raise ValueError(f"Unexpected matrix expression in {source}")
        matrix = ast.literal_eval(value.args[0])
        batch = ast.literal_eval(fields["batch"])
        base = ast.literal_eval(fields["iter_time"])
        scale = ast.literal_eval(fields["speedup"])
        if (batch != 512 or base <= 0 or len(matrix) != len(cpu)
                or any(len(row) != len(ram) or any(x <= 0 for x in row) for row in matrix)
                or matrix[cpu.index(3)][ram.index(62.5)] != 1
                or max(max(row) for row in matrix) != scale):
            raise ValueError(f"Invalid batch, matrix, or reference in {source}")
        profiles[family] = {
            "architecture": architecture, "arena_model_name": f"{family}__{VARIANT}",
            "artifact_model": cls, "source_path": source.as_posix(), "source_sha256": digest(synergy / source),
            "gpu_type": "v100", "gpus": 1, "layout": GPU_LAYOUT, "batch_images": batch,
            "iteration_seconds_at_3_cores_62_5_gb": base,
            "normalized_throughput": matrix, "peak_speedup": scale,
            "reference_iteration_seconds": base / scale, "reference_images_per_second": batch * scale / base,
        }
    return {
        "evidence": "external_simulator_profile_from_synergy", "source_repo": SYNERGY_URL,
        "source_commit": commit, "source_license": "MIT", "axis_source": job.as_posix(),
        "axis_source_sha256": digest(synergy / job), "cpu_cores": cpu, "host_memory_gb": ram,
        "used_host_memory_gb_at_least": 62.5,
        "interpretation": "The highest table rate is a resource-rich training reference, not a measured GPU-only ceiling.",
        "profiles": profiles,
    }


def write_trace(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_traces(source, profiles, config, out):
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        original = list(reader)
        fields = reader.fieldnames
    arrival_times = [int(row["submission_time"]) for row in original]
    origin = arrival_times[0]
    end = origin + config["round_seconds"] * config["rounds"]
    observed = [t for t in arrival_times if t <= end]
    if arrival_times != sorted(arrival_times) or len({r["job_id"] for r in original}) != len(original):
        raise ValueError("Expected unique IDs and a sorted official trace")
    variants = {}
    for scenario, setup in config["scenarios"].items():
        rng = random.Random(f"{config['seed']}:{scenario}")
        added = []
        if "small_job_arrival_share" in setup:
            offered = setup["small_job_arrival_share"]
            count = round(len(observed) * offered / (1 - offered))
            arrivals = sorted(rng.sample(observed, count))
        elif "burst_arrival_events" in setup:
            arrivals = [t for t in sorted(set(observed))[:setup["burst_arrival_events"]]
                        for _ in range(setup["small_jobs_per_event"])]
        else:
            arrivals = []
        assignments = list(profiles) * ceil(len(arrivals) / len(profiles))
        assignments = assignments[:len(arrivals)]
        rng.shuffle(assignments)
        durations = config["small_job_reference_durations_seconds"]
        reference_durations = durations * ceil(len(arrivals) / len(durations))
        reference_durations = reference_durations[:len(arrivals)]
        rng.shuffle(reference_durations)
        for i, (arrival, family, duration) in enumerate(zip(arrivals, assignments, reference_durations, strict=True)):
            profile = profiles[family]
            iterations = ceil(duration / profile["reference_iteration_seconds"])
            added.append(dict(job_id=str(uuid5(NAMESPACE_URL, f"arenacpu-task28/{config['seed']}/{scenario}/{i}")),
                              submission_time=arrival, num_iteration=iterations * config["arena_trace_iterations_per_simulated_iteration"],
                              model_name=profile["arena_model_name"], deadline=arrival + 2 * duration,
                              batch_size=profile["batch_images"], num_gpu=1, gpu_type="v100"))
        path = source if not added else out / scenario / TRACE.name
        if added:
            ordered = sorted([*original, *added], key=lambda r: int(r["submission_time"]))
            write_trace(path, fields, ordered)
        legacy = len(observed)
        variants[scenario] = {"scenario_config": setup, "trace_sha256": digest(path),
                              "official_jobs_in_window": legacy, "added_in_window": len(added),
                              "added_by_model": dict(Counter(assignments)), "reference_duration_counts": dict(Counter(reference_durations)),
                              "offered_small_job_share": len(added) / (legacy + len(added)),
                              "first_added_arrival_offset_s": arrivals[0] - origin if arrivals else None,
                              "last_added_arrival_offset_s": arrivals[-1] - origin if arrivals else None}
    return {"source_trace": TRACE.as_posix(), "source_trace_sha256": digest(source),
            "official_trace_jobs": len(original), "window_rounds": config["rounds"],
            "origin_trace_timestamp_s": origin, "last_included_arrival_s": end,
            "scenarios": variants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--synergy", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    config = read_json(DATA / "experiment.json")
    require_checkout(args.arena, config["arena_commit"])
    require_checkout(args.synergy, config["synergy_commit"])
    profiles = extract_profiles(args.synergy, config["synergy_commit"])
    write_json(args.out / "synergy_profiles.json", profiles)
    manifests = build_traces(args.arena / TRACE, profiles["profiles"], config, args.out / "traces")
    write_json(args.out / "trace_manifest.json", manifests)
    (args.out / "Synergy-LICENSE.txt").write_bytes((args.synergy / "LICENSE.md").read_bytes())
    for scenario, record in manifests["scenarios"].items():
        print(scenario, record["official_jobs_in_window"], record["added_by_model"])


if __name__ == "__main__":
    main()
