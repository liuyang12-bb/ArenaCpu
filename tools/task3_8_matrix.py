"""Freeze Task 3.8 closed-loop diagnostic policies before looking at results."""
import argparse
from pathlib import Path
from typing import NamedTuple

from task2_8_prepare import ROOT, digest, read_json, write_json
import task3_7_matrix as prior

BASE = ROOT / "results/task3_8"
SOURCES = prior.BASE
ARENA = prior.ARENA
PROTOCOL = ROOT / "docs/task3_8_protocol.md"
SEEDS = prior.SEEDS
SCENARIOS = ((90, 3, 6), (30, 3, 6), (90, 3, 3), (90, 6, 6))
POLICIES = ("joint", "gpu", "shared", "fixed_ram", "fixed_type", "fixed_width", "uniform")
CONTROLS = ("share", "preview")


class Cell(NamedTuple):
    mix: int
    load: int
    cpu: int
    seed: int
    policy: str


CELLS = tuple(Cell(*setting, seed, policy) for policy in POLICIES
              for setting in SCENARIOS for seed in SEEDS)


def folder(base, cell):
    return base / "runs" / f"m{cell.mix}_l{cell.load}_c{cell.cpu}_s{cell.seed}_{cell.policy}"


def legacy(cell):
    return prior.Cell(cell.mix, cell.load, cell.cpu, False, cell.seed, cell.policy)


def source(cell):
    return prior.inputs(SOURCES, legacy(cell))


def control(cell):
    return prior.folder(SOURCES, legacy(cell))


def build(arena):
    previous = prior.verify(SOURCES, arena)
    historical = read_json(SOURCES / "analysis.json")
    assert historical["freeze_sha256"] == digest(SOURCES/"freeze.json")
    assert historical["audit_sha256"] == digest(SOURCES/"audit.json")
    names = ("run.json", "jobs.json", "metrics.json", "rounds.jsonl.gz")
    controls = {}
    for s in SCENARIOS:
        for seed in SEEDS:
            for p in CONTROLS:
                path = control(Cell(*s, seed, p))
                controls[path.name] = {f: digest(path/f) for f in names}
    main = dict(zip(("mix", "load", "cpu"), SCENARIOS[0]))
    return dict(primary=dict(**main, policy="joint", control="share", strict_goal_pct=20),
                scenarios=[list(s) for s in SCENARIOS], seeds=list(SEEDS), policies=list(POLICIES),
                cells=len(CELLS), protocol_sha256=digest(PROTOCOL), oracle=previous["oracle"],
                previous_freeze_sha256=historical["freeze_sha256"],
                previous_audit_sha256=historical["audit_sha256"], controls=controls,
                modules={n: digest(Path(__file__).with_name(n+".py")) for n in
                         ("task3_8_matrix", "task3_8_run", "task3_8_plan", "task2_9_simulate")})


def verify(base=BASE, arena=ARENA):
    data = read_json(base/"freeze.json")
    if data != build(arena):
        raise ValueError("Task 3.8 freeze, source workload or controls changed")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arena", type=Path, default=ARENA)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if not a.verify:
        if (a.base/"freeze.json").exists() or (a.base/"runs").exists():
            parser.error("Select a fresh directory, or use --verify")
        write_json(a.base/"freeze.json", build(a.arena.resolve()))
    saved = verify(a.base, a.arena.resolve())
    print(saved["cells"], "replays,", len(saved["controls"]), "controls,", digest(a.base/"freeze.json"))
