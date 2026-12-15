"""Blinded follow-up using independent jobs and the prior Task 3.2 node solver."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_2_allocate import Planner as Allocator
import task3_8_holdout as h
import task3_8_matrix as m
import task3_8_run as replay

POLICIES = ("staged", "staged_cpu", "joint", "shared", "gpu")
CELLS = tuple(m.Cell(mix, 3, 6, seed, p) for p in POLICIES for mix in h.MIXES for seed in h.SEEDS)


class Staged:
    """Shared's placement search followed by the pre-existing node knapsack."""

    def __init__(self, placement, nodes, rates, catalog, cpu, move_ram):
        self.first = placement(nodes, rates, catalog, cpu, "shared")
        self.local = Allocator(catalog, cpu, 62.5, move_ram)
        self.nodes, self.rates = nodes, rates
        self.stats = self.first.stats

    def plan(self, active, previous, step):
        layout = self.first.plan(active, previous, step)
        groups = defaultdict(list)
        for j, (gpu, n, locations, _, _) in layout.items():
            if len(locations) == 1:
                groups[locations[0]].append(j)
        for node, members in groups.items():
            if len(members) < 2:
                continue
            gpu, capacity = self.nodes[node]
            members.sort()
            specs = []
            for j in members:
                r, n = active[j], layout[j][1]
                rate = self.rates[r["model_key"]][f"1_{gpu}_1_n_{n}_d"][0]
                specs.append((n, r["template"], r["k_samples_per_s"]/r["requested_gpus"], rate))
            plan = self.local.solve(capacity, tuple(specs))
            for j, (cpu, memory) in zip(members, plan, strict=True):
                g, n, loc, c, ram = layout[j]
                layout[j] = g, n, loc, cpu/n, memory/n
                self.stats["changed_cpu"] += int(abs(c*n-cpu)>1e-8)
                self.stats["changed_cache"] += int(abs(ram*n-memory)>1e-8)
        return layout


def spec(archive):
    frozen = read_json(m.BASE/"freeze.json")
    inputs = read_json(archive/"freeze.json")
    if inputs["oracle"] != frozen["oracle"]:
        raise ValueError("Holdout uses a different profile")
    modules = dict(frozen["modules"])
    for name in ("task3_8_validation", "task3_8_holdout", "task3_2_allocate"):
        modules[name] = digest(Path(__file__).with_name(name+".py"))
    return dict(primary=dict(mix=90, load=3, cpu=6, policy="staged", control="share", strict_goal_pct=20),
                holdout_sha256=digest(archive/"freeze.json"), modules=modules, oracle=inputs["oracle"],
                main_sha256=digest(m.BASE/"freeze.json"), cells=len(CELLS), policies=list(POLICIES),
                protocol_sha256=digest(ROOT/"docs/task3_8_validation_protocol.md"))


def launch(args):
    import task3_8_plan as plan
    archive, cell, sha = args
    original = plan.Planner

    def factory(nodes, rates, catalog, cpu, policy):
        if policy in ("staged", "staged_cpu"):
            return Staged(original, nodes, rates, catalog, cpu, policy == "staged")
        return original(nodes, rates, catalog, cpu, policy)

    with patch.object(m, "SOURCES", archive), patch.object(plan, "Planner", factory):
        return replay.replay(archive/"probes", cell, sha)


def verify(archive):
    base = archive/"probes"
    if read_json(base/"freeze.json") != spec(archive):
        raise ValueError("Stale validation inputs or protocol")
    return digest(base/"freeze.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=h.BASE)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    archive = a.archive.resolve()
    base = archive/"probes"
    h.verify(archive)
    m.verify()
    if not a.resume:
        if (base/"freeze.json").exists() or (base/"runs").exists():
            p.error("Use --resume or a fresh archive")
        write_json(base/"freeze.json", spec(archive))
    sha = verify(archive)
    tasks = []
    for c in CELLS:
        path = m.folder(base, c)
        if not path.exists():
            tasks.append((archive, c, sha))
        elif not (path/"metrics.json").is_file() or read_json(path/"run.json")["freeze_sha256"] != sha:
            p.error("Partial or foreign replay at "+str(path))
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    print(sha, len(tasks), "to run", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, result in enumerate(pool.map(launch, tasks), 1):
            print(i, *result, flush=True)
    verify(archive)
