"""Check that two Arena replays retained identical scheduling and execution traces."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zlib

from task2_8_prepare import read_json, write_json


WALL = {"schedule_mean_wall_s", "schedule_total_wall_s"}
INPUTS = ("arena_commit", "executor_sha256", "trace_sha256", "topology_sha256", "arena_db_sha256",
          "catalog_sha256", "rounds", "skip_rounds", "policy", "cpu", "ram", "percent", "seed",
          "supply", "input_map", "overhead")


def running_lines(path):
    """Yield newline-terminated records even if the gzip writer still has an open member."""
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    partial = b""
    with path.open("rb") as stream:
        # Bound the read by the size at entry so a growing log is a finite snapshot.
        remaining = path.stat().st_size
        while remaining:
            chunk = stream.read(min(remaining, 16384))
            if not chunk:
                break
            remaining -= len(chunk)
            lines = (partial + dec.decompress(chunk)).split(b"\n")
            partial = lines.pop()
            yield from (line.rstrip(b"\r") for line in lines)
            if dec.unused_data:
                raise ValueError("Unexpected trailing data in single-member rounds log")


def closed_lines(path):
    with gzip.open(path, "rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                raise ValueError("Incomplete final record in closed rounds log")
            yield line.rstrip(b"\r\n")


def first_difference(a, b, path="$"):
    """Return a compact path and scalar values, preserving every list's ordering."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            if key not in a or key not in b:
                return {"path": f"{path}.{key}", "missing": "a" if key not in a else "b"}
            if a[key] != b[key]:
                return first_difference(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return first_difference(x, y, f"{path}[{i}]")
        if len(a) != len(b):
            return {"path": path + ".length", "a": len(a), "b": len(b)}
    elif a != b:
        return {"path": path, "a": str(a)[:120], "b": str(b)[:120]}
    return None


def compare(a, b, prefix=None):
    if prefix is not None and prefix <= 0:
        raise ValueError("Prefix length must be positive")
    configs = [read_json(path / "run.json") for path in (a, b)]
    inputs = [{key: cfg[key] for key in INPUTS if key in cfg} for cfg in configs]
    report = {
        "mode": "full" if prefix is None else "prefix",
        "runs": [{"directory": f"{path.parent.name}/{path.name}", "inputs": values,
                  "observe": cfg.get("observe", False), "fast": cfg.get("fast", False),
                  "observer_sha256": cfg.get("observer_sha256"), "fast_sha256": cfg.get("fast_sha256")}
                 for path, cfg, values in zip((a, b), configs, inputs)],
        "input_difference": first_difference(*inputs),
        "compared_rounds": 0, "different_rounds": 0, "first_round_difference": None,
        "jobs_equal": None, "metrics_equal": None,
    }
    reader = closed_lines if prefix is None else running_lines
    left, right = (reader(p / "rounds.jsonl.gz") for p in (a, b))
    hashes = sha256(), sha256()
    try:
        while prefix is None or report["compared_rounds"] < prefix:
            x, y = next(left, None), next(right, None)
            if x is None or y is None:
                report["logs_exhausted"] = [x is None, y is None]
                break
            index = report["compared_rounds"]
            for line, checksum in zip((x, y), hashes):
                checksum.update(line + b"\n")
            row = json.loads(x)
            if x != y or row.get("round") != index:
                report["different_rounds"] += 1
                if report["first_round_difference"] is None:
                    diff = first_difference(row, json.loads(y))
                    report["first_round_difference"] = {
                        "index": index, "detail": diff or ("nonsequential index" if x == y else "serialization"),
                    }
            report["compared_rounds"] += 1
    finally:
        left.close()
        right.close()
    report["rounds_sha256_lf"] = [h.hexdigest() for h in hashes]
    count = report["compared_rounds"]
    same = count > 0 and report["different_rounds"] == 0
    report["common_lines_equal"] = same
    if prefix is not None:
        report["requested_prefix"] = prefix
        report["prefix_complete"] = count == prefix
        report["passed"] = same and report["prefix_complete"] and inputs[0] == inputs[1]
        return report

    jobs = [read_json(p / "jobs.json") for p in (a, b)]
    metrics = [{k: v for k, v in read_json(p / "metrics.json").items() if k not in WALL} for p in (a, b)]
    report.update(
        job_counts=list(map(len, jobs)), jobs_equal=jobs[0] == jobs[1],
        first_job_difference=first_difference(*jobs),
        ignored_metrics=sorted(WALL), metrics_equal=metrics[0] == metrics[1],
        first_metric_difference=first_difference(*metrics),
        complete_logs=all(report["logs_exhausted"]) and all(
            m["rounds"] == count and count >= cfg["rounds"] and m["submitted"] == len(records)
            for cfg, m, records in zip(configs, metrics, jobs)),
    )
    report["passed"] = (same and report["complete_logs"] and inputs[0] == inputs[1]
                        and report["jobs_equal"] and report["metrics_equal"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--prefix", type=int, help="Compare only the first N complete lines of each rounds log")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.a, args.b, args.prefix)
    write_json(args.out, report)
    print(f"{report['mode']} compared {report['compared_rounds']} rounds, "
          f"{report['different_rounds']} differences, passed={report['passed']}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
