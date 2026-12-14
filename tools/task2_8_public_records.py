"""Strip machine-local paths from the public run records and retain local originals."""

import argparse
import gzip
import json
from pathlib import Path

from task2_7_public_records import decode_log, portable
from task2_8_prepare import ROOT, read_json


def publish(results, arena):
    paths = [(arena, "${ARENA_CHECKOUT}"), (ROOT, "${PROJECT_ROOT}"),
             (arena.parent.parent, "${ARENA_WORKSPACE}"), (Path.home(), "${USER_HOME}")]
    runs = sorted(path for policy in ("fcfs", "crius") for path in (results / policy).glob("*/run.json"))
    if not runs or any(read_json(manifest).get("exit_code") != 0 for manifest in runs):
        raise ValueError("Public run records require completed simulations")
    for file in [*(item for m in runs for item in (m, m.with_name("stdout.log.gz"), m.with_name("stderr.log"))),
                 results / "cpu" / "run_log.jsonl"]:
        original = file.read_bytes()
        compressed = file.suffix == ".gz"
        raw = gzip.decompress(original) if compressed else original
        value = decode_log(raw)
        cleaned = portable(paths, value)
        if cleaned == value:
            continue
        if file.suffix == ".json":
            json.loads(cleaned)
        if file.suffix == ".jsonl":
            for line in cleaned.splitlines():
                json.loads(line)
        backup = results / "work/private_records" / file.relative_to(results)
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            backup.write_bytes(original)
        public = cleaned.encode("utf-8")
        file.write_bytes(gzip.compress(public, mtime=0) if compressed else public)
        print(file.relative_to(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/task2_8")
    args = parser.parse_args()
    publish(args.runs.resolve(), args.arena.resolve())
