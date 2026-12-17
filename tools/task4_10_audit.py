"""Check a drained 4.10 ledger against its own frozen workload and the 4.9 invariants."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from task2_8_prepare import digest, read_json
from task3_9_slots import check
import task4_9_audit as prior


SEEDS = frozenset(range(51001, 51009)) | frozenset(range(51101, 51109))
LABELS = {"low_sensitivity", "cpu_sensitive", "cpu_cache_sensitive"}
LOCK = Lock()
EXPLICIT_SERVICE = prior.check_service


def check_service(e, width, previous, label):
    """An opaque GPU layout may still be limited by one balanced pass of input."""
    check(prior.AP_FIELDS <= e.keys(), label+" missing service evidence")
    if e["ap"] is not None or e["host_cap"] is None:
        return EXPLICIT_SERVICE(e, width, previous, label)
    cap, f, g = e["host_cap"], e["fraction"], e["gpu_samples_per_s"]
    check(e["best_ap"] is None and prior.positive(cap)
          and prior.positive(f) and f <= 1 and prior.positive(e["scalar"])
          and isclose(g, e["scalar"], rel_tol=1e-12), label+" invalid opaque GPU anchor or host cap")
    if not e["changed"]:
        check(previous is not None and (width < previous[0] or previous == (width, None)),
              label+" unpaid switch to opaque AP")
    check(isclose(e["effective_samples_per_s"], min(g*f, cap), rel_tol=1e-12),
          label+" invalid balanced-input proxy service")


def verify(path: Path) -> dict:
    """Read only. Reuse the multi-level admission, slot, quota, AP and service audits."""
    path = Path(path).resolve()
    base = path.parents[1]
    m = read_json(path / "run.json")
    seed = m["seed"]
    check(type(seed) is int and seed in SEEDS and m["mq_scenario"] == "balanced",
          "Unexpected 4.10 window or queue")
    freeze = base / "freeze.json"
    frozen = read_json(freeze)
    check(m["freeze_sha256"] == digest(freeze), "Stale workload freeze")
    src = base / "holdout/inputs" / f"m30_l3_s{seed}"
    meta = frozen["inputs"][src.name]
    check(meta["seed"] == seed and read_json(src / "meta.json") == meta, "Changed input metadata")
    labels = Counter(read_json(src / "labels.json").values())
    check(labels.keys() <= LABELS and labels == meta["templates"]
          and sum(labels.values()) == meta["jobs"] == 320, "Invalid host labels")
    # The old runner still passes 50 as a placeholder. The explicit assignment
    # for each job is checked against labels.json by check_jobs in the 4.9 audit.
    sensitive = labels["cpu_sensitive"] + labels["cpu_cache_sensitive"]
    pct = meta.get("sensitive_pct", m.get("sensitive_pct"))
    check(m["percent"] == 50 and type(pct) in (int, float) and 0 <= pct <= 100
          and m.get("sensitive_pct", pct) == pct and abs(meta["jobs"]*pct/100 - sensitive) <= .5,
          "Declared sensitivity share does not match the workload")
    # Serialize the module-level path override. The old auditor restores its own
    # callbacks and checks the hashes of trace, labels, topology and queue levels.
    with LOCK, patch.object(prior, "BACKGROUND", base), patch.object(prior, "check_service", check_service):
        return prior.verify(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="+")
    for run in parser.parse_args().path:
        print(json.dumps(dict(run=run.name, **verify(run)), allow_nan=False))
