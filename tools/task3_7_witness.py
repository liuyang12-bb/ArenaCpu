"""Rebuild each saved largest-gain round jointly from the two endpoint placements."""
import argparse
from collections import defaultdict
import gzip
from math import isclose
from pathlib import Path

from task2_8_prepare import read_json, digest, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_2_allocate import Planner
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_7_matrix import BASE, CELLS, SPEC, inputs, folder


def verify_round(example, cell, path, nodes, catalog):
    run = load_run(path)
    with gzip.open(path/"rounds.jsonl.gz", "rb") as log:
        original = next(r for r in map(loads, log) if r["round"] == example["round"])
    entries = {j["job"]:j for j in original["running"]}
    residents = defaultdict(set)
    for uid, item in entries.items():
        for node, *_ in item["nodes"]:
            residents[node].add(uid)
    pairs = {}
    for ordinal, move in enumerate(example["moves"], 1):
        a, b, j, k = (move[key] for key in ("a", "b", "send", "receive"))
        require(a != b and a not in pairs and b not in pairs and nodes[a][0] == nodes[b][0],
                "Not a disjoint same-type action")
        require(all(len(entries[z]["nodes"]) == 1 for z in residents[a] | residents[b]),
                "Distributed neighbour in saved action")
        require(j in residents[a] and (not k or (k in residents[b] and
                entries[j]["nodes"][0][1] == entries[k]["nodes"][0][1])), "Invalid move")
        residents[a].remove(j)
        residents[b].add(j)
        if k:
            residents[b].remove(k)
            residents[a].add(k)
        pairs[a] = pairs[b] = ordinal
    alloc = Planner(catalog, cell.cpu, 62.5, True)
    model = HostModel(catalog, "share", cell.cpu, 62.5, "cards")
    detail = []
    for node, ordinal in pairs.items():
        ids = sorted(residents[node])
        if not ids:
            continue
        specs = []
        for uid in ids:
            rec, item = run.jobs[uid], entries[uid]
            specs.append((item["nodes"][0][1], rec["template"], rec["k_samples_per_s"]/rec["requested_gpus"],
                          item["gpu_samples_per_s"]))
        gpu, capacity = nodes[node]
        quotas = alloc.solve(capacity, tuple(specs))
        require(sum(s[0] for s in specs) <= capacity and sum(c for c, _ in quotas) <= cell.cpu*capacity+1e-7
                and sum(r for _, r in quotas) <= 62.5*capacity+1e-7, "Overspent node")
        for uid, (cpu, ram) in zip(ids, quotas, strict=True):
            rec, item = run.jobs[uid], entries[uid]
            prev, cards, old_cpu, old_ram = item["nodes"][0]
            require(gpu == item["gpu"], "Changed GPU type")
            old = item["effective_samples_per_s"]
            new = min(item["gpu_samples_per_s"], model.limit(rec, [(node, cards, cpu, ram)]))
            cost = min(40, 10*cards)
            time = 300-(cost if item["changed"] else 0)
            extra = cost if prev != node else 0
            def service(rate, duration):
                steps = min(item["remaining_iterations"], duration*rate/rec["batch"])
                return steps*rec["reference_seconds"]/rec["input_iter"]
            delta = service(new, time-extra) - service(old, time)
            detail.append(dict(run=path.name, round=example["round"], action=ordinal, job=uid,
                               template=rec["template"], gpu=gpu, cards=cards, before=prev, after=node,
                               cpu_before=old_cpu, cpu_after=cpu, ram_before=old_ram, ram_after=ram,
                               rate_before=old, rate_after=new, extra_seconds=extra,
                               free_reference_s=service(new, time)-service(old, time), paid_reference_s=delta))
    for ordinal, move in enumerate(example["moves"], 1):
        subset = [r for r in detail if r["action"] == ordinal]
        require(len(subset)==move["affected"] and sum(r["paid_reference_s"] < -1e-7 for r in subset)==move["harmed"],
                "Incorrect collateral impact")
        for field in ("free", "paid"):
            require(isclose(sum(r[field+"_reference_s"] for r in subset), move[field], abs_tol=1e-7),
                    "Movement service mismatch")
    require(len({r["job"] for r in detail})==len(detail) and
            isclose(sum(r["paid_reference_s"] for r in detail), example["paid"], abs_tol=1e-7),
            "Joint replay failed")
    return detail


def main(base):
    data = read_json(base/"headroom.json")
    require(data["audit_sha256"] == digest(base/"audit.json") and data["freeze_sha256"] == digest(base/"freeze.json"),
            "Changed inputs")
    samples = {r["run"]: r for r in data["provenance"]}
    rows, actions, rounds = [], 0, 0
    catalog = read_json(CATALOG)
    for cell in CELLS:
        if cell.policy != "preview" or cell.capped:
            continue
        path = folder(base, cell)
        item = samples.pop(path.name)
        require(all(digest(path/f) == value for f, value in item["sources"].items()), "Stale logs")
        example = item["example"]
        if not example:
            continue
        nodes = topology(inputs(base,cell)/SPEC)
        rows.extend(verify_round(example, cell, path, nodes, catalog))
        rounds += 1
        actions += len(example["moves"])
    require(not samples and rounds, "Unmatched runs")
    write_csv(base/"witness_jobs.csv", rows)
    write_json(base/"witness.json", dict(rounds=rounds, actions=actions, affected=len(rows),
               selection="Highest additional paid service round of each run with positive opportunities. "
                         "Illustration only. Not an average.",
               witness_sha256=digest(base/"witness_jobs.csv"), headroom_sha256=digest(base/"headroom.json")))
    print("Verified", rounds, "saved rounds,", actions, "actions,", len(rows), "job observations.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    main(p.parse_args().base)
