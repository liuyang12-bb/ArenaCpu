"""Query an exact Arena configuration and its semi-synthetic host-limited rate."""

import argparse
import json
from pathlib import Path

from task2_9_profiles import CATALOG, TEMPLATES, read_json
from task2_9_simulate import HostModel


def query(catalog, model, device, reference_device, template, cpu, ram, supply=1.10, degrees=None, anchored=False):
    index = {(row["model_key"], row["device_key"]): row for row in catalog["optimal"]}
    current, reference = (index.get((model, key)) for key in (device, reference_device))
    if not current or not reference:
        return {"status": "not_found", "missing_device_keys":
                [key for key in dict.fromkeys((device, reference_device)) if (model, key) not in index]}
    batch = int(model.rsplit("_", 1)[-1])
    gpu_rate = batch / round(batch / round(current["samples_per_second"], 3), 3)
    source = "arena_optimal_scalar"
    if degrees is not None:
        candidate = next((entry for group in catalog["parallel_candidates"]
                          if (group["model_key"], group["device_key"]) == (model, device)
                          for entry in group["candidates"] if tuple(entry["degrees"]) == tuple(degrees)), None)
        if candidate is None:
            return {"status": "not_found", "missing_parallel_degrees": degrees}
        gpu_rate = candidate["anchored_samples_per_second" if anchored else "estimate_samples_per_second"]
        source = "semi_synthetic_optimal_anchor" if anchored else "arena_estimate"
    host = HostModel(catalog, "prop", cpu, ram, "cards")
    cards = int(current["gpus_per_host"])
    reference_gpu_rate = batch / round(batch / round(reference["samples_per_second"], 3), 3)
    record = {"template": template, "requested_gpus": int(reference["num_gpus"]),
              "k_samples_per_s": supply * reference_gpu_rate}
    if cpu < catalog["cpu_per_gpu"][0] or ram < catalog["ram_gb_per_gpu"][0]:
        return {"status": "not_found", "missing_host_point": {"cpu_per_gpu": cpu, "ram_gb_per_gpu": ram}}
    limit = host.limit(record, [(f"node_{i}", cards, cpu * cards, ram * cards)
                                for i in range(int(current["num_hosts"]))])
    return {"status": "found", "model": model, "device": device, "reference_device": reference_device,
            "gpu_source": source, "gpu_samples_per_s": gpu_rate, "parallel_degrees": degrees,
            "host_source": catalog["host_evidence"], "template": template, "cpu_per_gpu": cpu, "ram_gb_per_gpu": ram,
            "above_maximum_tabulated_axis": bool(host.lookups["above_last_tabulated_row_or_column"]),
            "k_samples_per_s": record["k_samples_per_s"], "supply_samples_per_s": limit,
            "effective_samples_per_s": min(limit, gpu_rate)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("device")
    parser.add_argument("--reference-device", required=True)
    parser.add_argument("--template", choices=TEMPLATES, required=True)
    parser.add_argument("--cpu", type=float, required=True)
    parser.add_argument("--ram", type=float, required=True)
    parser.add_argument("--supply", type=float, default=1.10)
    parser.add_argument("--degrees", type=int, nargs=3)
    parser.add_argument("--anchored", action="store_true")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    args = parser.parse_args()
    if not 0 < args.supply < float("inf") or not all(0 <= x < float("inf") for x in (args.cpu, args.ram)):
        parser.error("The host budgets and supply multiplier must be finite")
    print(json.dumps(query(read_json(args.catalog), args.model, args.device, args.reference_device, args.template,
                           args.cpu, args.ram, args.supply, args.degrees, args.anchored),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
