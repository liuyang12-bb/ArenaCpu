"""Summarize successful Task 1 runs and compare numeric outputs of repeat runs."""

import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "arena_baseline"
DIRS = {"thr": "thr", "jct": "jct", "queuing_time": "queuing_time"}


def collect(run):
    run_info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    policy = run_info["policy"]
    logs = (run / "stdout.log").read_text(encoding="utf-8", errors="replace")
    rounds = [int(x) for x in re.findall(r"Event-stream scheduling round:\s+(\d+)", logs)]
    expected = run_info["rounds_requested"]
    if rounds != list(range(expected)) or "GPU runtime modules loaded: []" not in logs:
        raise ValueError(f"Incomplete round sequence or unexpected runtime imports: {run.name}")
    outputs = {kind: np.load(run / "metrics" / directory / f"{policy}_{kind}.npy", allow_pickle=False)
               for kind, directory in DIRS.items()}
    if (len(outputs["thr"]) != expected or any(a.ndim != 1 or not np.isfinite(a).all() or (a < 0).any()
                                              for a in outputs.values())):
        raise ValueError(f"Unexpected metric output: {run.name}")
    avg = lambda a: float(a.mean()) if a.size else None
    return outputs, {
        "policy": policy, "rounds": expected, "wall_seconds": run_info["wall_seconds"],
        "mean_cluster_throughput_samples_per_s": avg(outputs["thr"]),
        "peak_cluster_throughput_samples_per_s": float(outputs["thr"].max()),
        "completed_jobs": len(outputs["jct"]), "mean_completed_job_jct_s": avg(outputs["jct"]),
        "queue_time_records": len(outputs["queuing_time"]), "mean_queue_time_s": avg(outputs["queuing_time"]),
    }


def main():
    summaries, samples = {}, {}
    for run in sorted(ROOT.glob("philly_*")):
        manifest = run / "run.json"
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")).get("exit_code") != 0:
            continue
        samples[run.name], summaries[run.name] = collect(run)
    comparisons = {}
    for run in samples:
        if run.endswith("_repeat") and (original := run.removesuffix("_repeat") + "_cpu") in samples:
            comparisons[run] = {name: bool(np.array_equal(samples[run][name], samples[original][name]))
                                for name in DIRS}
    result = {"runs": summaries, "exact_repeat_comparisons": comparisons}
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (ROOT / "summary.json").write_text(output, encoding="utf-8")
    print(output, end="")
    return 0 if all(all(fields.values()) for fields in comparisons.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
