"""Inspect additional Synergy source tables without importing its training code."""

import argparse
import ast
from pathlib import Path

from task2_8_prepare import digest, read_json, require_checkout, source_assignments, write_json
from task2_9_profiles import CATALOG


def inspect(checkout, catalog):
    require_checkout(checkout, catalog["synergy_commit"])
    single = ("alexnet", "mobilenet", "deepspeech")
    multi = ("res18", "res50", "shufflenet")
    cores = catalog["cpu_per_gpu"]
    memory = catalog["ram_gb_per_gpu"]
    results = {}
    for model, count in [(name, 1) for name in single] + [(name, n) for name in multi for n in (1, 2, 4)]:
        name = f"{model}_{count}"
        relative = Path(f"simulator/models/{name}.py")
        path = checkout / relative
        stats = source_assignments(path, name, "update_stats")
        expression = stats["tput"]
        if ast.unparse(expression.func) != "np.array" or len(expression.args) != 1:
            raise ValueError(f"Unexpected matrix at {relative}")
        rows = ast.literal_eval(expression.args[0])
        peak = ast.literal_eval(stats["speedup"])
        result = {"path": relative.as_posix(), "sha256": digest(path), "gpu_count_in_artifact": count,
                  "batch_metadata": ast.literal_eval(stats["batch"]),
                  "iteration_time_metadata_s": ast.literal_eval(stats["iter_time"]), "peak_table_multiplier": peak,
                  "matrix_shape": [len(rows), sorted(set(map(len, rows)))],
                  "zero_entries": sum(sum(value == 0 for value in row) for row in rows)}
        if (count == 1 and len(rows) == len(cores)
                and all(len(row) == len(memory) + 1 for row in rows)
                and max(max(row) for row in rows) == peak):
            fractions = [[value / peak for value in row[1:]] for row in rows]
            if any(not 0 < x <= 1 or (i and x < fractions[i - 1][j]) or (j and x < row[j - 1])
                   for i, row in enumerate(fractions) for j, x in enumerate(row)):
                raise ValueError(f"Nonmonotone or invalid supplemental single-GPU profile at {relative}")
            result["fractions"] = fractions
            result["scope"] = "single-GPU artifact shape; excluded from the primary simulated workloads"
        else:
            result["scope"] = "multi-GPU source metadata only; no 1-GPU axis transfer or zero-value imputation"
        results[name] = result
    return {"synergy_commit": catalog["synergy_commit"], "single_gpu_cpu": cores,
            "single_gpu_ram_gb": memory, "artifact_tables": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synergy", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=CATALOG.with_name("synergy_supplemental.json"))
    args = parser.parse_args()
    audit = inspect(args.synergy.resolve(), read_json(CATALOG))
    write_json(args.out, audit)
    print(f"Inspected {len(audit['artifact_tables'])} external tables")


if __name__ == "__main__":
    main()
