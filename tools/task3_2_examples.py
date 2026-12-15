"""Extract an early direct GPU lookup where the node-local quota changes useful speed."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from task2_8_prepare import read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import load_run
from task3_2_audit import ARENA, SPEC
from task3_2_matrix import BASE, dirname


def first_example(run_dir, nodes, catalog, memory):
    run = load_run(run_dir)
    m = run.manifest
    h = HostModel(catalog, "share", m["cpu"], m["ram"], m["input_map"])
    with gzip.open(run_dir / "rounds.jsonl.gz", "rb") as f:
        for row in map(json.loads, f):
            if row["round"] >= m["rounds"]:
                break
            by_node = defaultdict(list)
            for item in row["running"]:
                for node, *_ in item["nodes"]:
                    by_node[node].append(item)
            for node, peers in sorted(by_node.items()):
                if len(peers) != 2 or any(len(x["nodes"]) != 1 or x["evidence"] != "exact" for x in peers):
                    continue
                kind, cap = nodes[node]
                if sum(item["nodes"][0][1] for item in peers) != cap:
                    continue
                jobs = []
                for item in peers:
                    job = run.jobs[item["job"]]
                    _, k, c, ram = item["nodes"][0]
                    c0, m0 = h.node_share(cap, cap, k)
                    gpu = item["gpu_samples_per_s"]
                    base = min(gpu, h.limit(job, [(node, k, c0, m0)]))
                    fixed_ram = min(gpu, h.limit(job, [(node, k, c, m0)]))
                    rate = item["effective_samples_per_s"]
                    jobs.append(dict(job=job["job"], model=job["model_key"], template=job["template"],
                                     gpu_count=k, equal_cpu=c0, actual_cpu=c, equal_ram=m0, actual_ram=ram,
                                     gpu_rate=gpu, equal_rate=base, fixed_ram_rate=fixed_ram,
                                     actual_rate=rate, benefit=rate-base,
                                     ram_benefit=rate-fixed_ram))
                if (sum(j['ram_benefit' if memory else 'benefit'] > 1e-8 for j in jobs)
                        and min(j['benefit'] for j in jobs) >= -1e-8):
                    return dict(run=run.name, round=row["round"], node=node, gpu=kind, capacity=cap,
                                cpu_budget=cap*m["cpu"], ram_budget=cap*m["ram"], jobs=jobs)
    raise ValueError(f"No matching node in {run.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--arena", type=Path, default=ARENA)
    args = p.parse_args()
    nodes, catalog = topology(args.arena / SPEC), read_json(CATALOG)
    result = {}
    for cpu, ram in ((3, 62.5), (6, 62.5), (12, 93.75)):
        path = args.out / "runs" / dirname((cpu, 2901, "joint", ram))
        result[str(cpu)] = first_example(path, nodes, catalog, cpu == 12)
    write_json(args.out / "examples.json", result)


if __name__ == "__main__":
    main()
