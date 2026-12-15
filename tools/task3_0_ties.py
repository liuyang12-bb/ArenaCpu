"""Necessary-condition probe for handing freed source cards to a waiting job."""
import argparse
from collections import Counter
from contextlib import ExitStack
from gzip import open as gzopen
from pathlib import Path
from task2_8_prepare import ROOT, digest, read_json, write_json
try:
    from orjson import loads
except ImportError:
    from json import loads


def probe(run, out):
    jobs = read_json(run / "jobs.json")
    refs = {}
    for r in jobs:
        if r["reference_source"] == "requested_official_exact":
            hosts, gpu, _, _, width, _ = r["reference_device_key"].split("_")
            refs[r["job"]] = (gpu, int(hosts), int(width))
    nodes = read_json(run / "nodes.json")
    counters = Counter()
    matches = set()
    examples = []

    def rooms(base, gpu, width, patch):
        return sum(patch.get(n, base.get(n, [])).count("") >= width
                   if n in base or n in patch else cap >= width
                   for n, (kind, cap) in nodes.items() if kind == gpu)

    with ExitStack() as stack:
        def lines(path):
            return map(loads, stack.enter_context(gzopen(path, "rb")))
        timing = lines(run / "rounds.jsonl.gz")
        decisions = lines(run / "decisions.jsonl.gz")
        current = next(timing)
        for row in lines(out / "scores.jsonl.gz"):
            if row["round"] < 960 or row["kind"] != "upgrade":
                continue
            for x in row["feasible"]:
                if (x["move"] != "htc" or x["pre"][0] <= x["post"][0] + 1e-8 or
                        abs(x["pre"][3] - x["post"][3]) > 1e-8 or x["net"][3] < -1e-8
                        or x["bystander_loss"] > 1e-8):
                    continue
                counters["neutral"] += 1
                if not x["strict"] or not row["pending"]:
                    continue
                counters["strict_with_queue"] += 1
                while current["round"] < row["round"]:
                    current = next(timing)
                assert len(current["pending"]) == row["pending"]
                source = x["direction"].split("->")[0]
                for waiting in current["pending"]:
                    if waiting not in refs or refs[waiting][0] != source:
                        continue
                    if "trial" not in row:
                        row["trial"] = next(d for d in decisions if d["seq"] == row["seq"])
                    d = row["trial"]
                    _, hosts, width = refs[waiting]
                    patch = d["candidates"][x["i"]]["rows"]
                    if rooms(d["base"], source, width, {}) < hosts <= rooms(d["base"], source, width, patch):
                        counters["newly_room_for_request"] += 1
                        counters["last_step"] += row["last"]
                        matches.add(waiting)
                        if len(examples) < 3:
                            examples.append([row["round"],row["seq"],x["i"],x["job"],waiting,source])
                        break
    return dict(run=run.name, counts=dict(counters), distinct_matches=len(matches), examples=examples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=ROOT / "results/task3_0")
    base = p.parse_args().base
    rows = []
    for run in sorted((base / "runs").iterdir()):
        if run.is_dir():
            r = probe(run, base / "analysis" / run.name)
            rows.append(r)
            print(r)
    write_json(base / "ties.json", dict(runs=rows, analyzer=digest(Path(__file__))))
