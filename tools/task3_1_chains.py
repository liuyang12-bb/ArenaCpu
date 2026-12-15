"""Post-hoc mechanism check for the HostAware upgrade threshold."""
import argparse
import gzip
import json
from pathlib import Path
from itertools import pairwise, zip_longest

from task2_8_prepare import read_json, write_json
from task3_1_analysis import DEFAULT, load_run, check_pair
from task3_1_policy import EPS


def events(path):
    with gzip.open(path / "decisions.jsonl.gz", "rb") as stream:
        yield from map(json.loads, stream)


def chosen(d):
    if d["kind"] != "upgrade" or d["selected"] is None:
        return None
    return d["candidates"][d["selected"]]


def adjacent(steps):
    for index, (a, b) in enumerate(pairwise(steps)):
        x, y = chosen(a), chosen(b)
        if (a["round"] == b["round"] and x and y and x[0] == y[0]
                and x[2] <= EPS < y[2]):
            yield dict(round=a["round"], log_index=index, job=x[0],
                       first=x[2], second=y[2], first_nodes=a["nodes"], second_nodes=b["nodes"])


def observation(path, run, index, job):
    with gzip.open(path / "rounds.jsonl.gz", "rb") as stream:
        row = next(x for x in map(json.loads, stream) if x["round"] == index)
    end = next((x for x in row["running"] if x["job"] == job), None)
    return dict(final_placement=end, jct_s=run.jobs[job]["jct_s"])


def analyze(paths):
    a, b = map(load_run, paths)
    check_pair(a, b)
    veto, rank = paths
    first = None
    for index, (x, y) in enumerate(zip_longest(events(veto), events(rank))):
        if x != y:
            if (not x or not y or x["kind"] != "upgrade" or y["kind"] != "upgrade"
                    or x["round"] != y["round"] or x["candidates"] != y["candidates"]
                    or x["selected"] is not None or not chosen(y) or chosen(y)[2] > EPS):
                raise ValueError("First logged difference is not an upgrade threshold decision")
            j, _, score = chosen(y)
            first = dict(round=x["round"], log_index=index, job=j, score=score,
                         candidate_count=len(y["candidates"]), intermediate_nodes=y["nodes"],
                         host_aware=observation(veto, a, x["round"], j),
                         host_rank=observation(rank, b, x["round"], j))
            break
    pairs = list(adjacent(events(rank)))
    return dict(host_rank=b.name, host_aware=a.name, first_divergence=first,
                adjacent_pairs=len(pairs), distinct_jobs=len({d["job"] for d in pairs}),
                during_submissions=sum(d["round"] < b.manifest["rounds"] for d in pairs), pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=DEFAULT / "runs")
    args = p.parse_args()
    result = []
    for path in sorted(args.runs.glob("*_host_rank")):
        if "wall_seconds" not in read_json(path / "run.json"):
            raise ValueError("Incomplete run")
        match = path.with_name(path.name.removesuffix("_host_rank") + "_host_aware")
        result.append(analyze((match, path)))
    if not result:
        raise ValueError("No threshold ablation")
    write_json(args.runs.parent / "chains.json", result)


if __name__ == "__main__":
    main()
