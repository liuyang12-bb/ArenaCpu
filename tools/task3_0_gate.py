"""Collapse repeated search passes to the last selected upgrade per round.

No new allocation is applied. Each decision is an offline 300-second probe.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from itertools import groupby
import json
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task3_0_candidates import P, EPS, VARIANTS, windows
from task3_0_slots import endpoint

try:
    from orjson import loads
except ImportError:
    from json import loads


def inspect(decision, score):
    """Compare a common set of strict candidates, preserving Arena's tie priority."""
    index = score["arena"]
    valid = [v for v in score["feasible"] if v["strict"]]
    first = next((v for v in valid if v["i"] == index), None)
    if first is None:
        return {}
    upgrade = score["kind"] == "upgrade"
    pool = [first] + [x for x in valid if x is not first]
    if upgrade:
        pool.append(dict(i=None, net=[0.] * len(VARIANTS), job=None, move="stay"))
    gpu = max(pool, key=lambda x: x["net"][0])
    idle = max((x for x in pool if x["i"] is not None), key=lambda x: x["idle"])
    best = max(pool, key=lambda x: x["net"][P])
    anchor = first["net"][P]
    hurdle = max(anchor, gpu["net"][P], idle["net"][P], 0. if upgrade else float("-inf"))
    gains = [x for x in valid if x["net"][P] > hurdle + EPS]
    same = [x for x in gains if x["job"] == first["job"]]
    return dict(anchor=index, gpu=gpu["i"], idle=idle["i"], best=best["i"], target=best["job"],
                target_before=first["job"], action=best["move"], valid=len(valid),
                arena_net=anchor, best_net=best["net"][P], gpu_net=gpu["net"][P], idle_net=idle["net"][P],
                gain_over_controls=max(0., best["net"][P] - hurdle),
                beats_arena=best["net"][P] > anchor + EPS, beats_controls=bool(gains),
                same_target=bool(same), same_card=any(
                    first["move"] == x["move"] == "htc" for x in same),
                no_bystander_loss=any(x["bystander_loss"] <= EPS for x in gains),
                idle_better=idle["net"][P] > anchor + EPS,
                gpu_better=gpu["net"][P] > anchor + EPS,
                outcomes={v: max(x["net"][t] for x in pool) > max(first["net"][t],
                    gpu["net"][t], idle["net"][t], 0. if upgrade else float("-inf")) + EPS
                    for t, v in enumerate(VARIANTS)})


def audit(run, out):
    streams = {}
    stats = defaultdict(Counter)
    jobs = defaultdict(set)
    examples = defaultdict(list)
    with ExitStack() as stack:
        for name, src in [("timing", run / "rounds.jsonl.gz"), ("dec", run / "decisions.jsonl.gz"),
                          ("scores", out / "scores.jsonl.gz")]:
            streams[name] = map(loads, stack.enter_context(gzip.open(src, "rb")))
        log = stack.enter_context(gzip.open(out / "gate_steps.jsonl.gz", "wt", compresslevel=2))
        scored = streams["scores"]
        stream = groupby(streams["dec"], key=lambda x: x["round"])
        tick, group = next(stream, (None, []))
        previous = {}
        for row in streams["timing"]:
            i = row["round"]
            steps = list(group) if i == tick else []
            if i == tick:
                tick, group = next(stream, (None, []))
            physical = endpoint(steps, row, previous)
            previous = physical
            chosen = [x for x in steps if x["kind"] == "upgrade" and x["selected"] is not None]
            for d in steps:
                if d["kind"] == "restart":
                    continue
                s = next(scored)
                assert d["seq"] == s["seq"] and d["selected"] == s["arena"]
                if d["selected"] is None:
                    continue
                stage = d["kind"]
                if stage == "upgrade" and d is not chosen[-1]:
                    continue
                equal = True
                if stage == "upgrade":
                    trial = d["base"] | d["candidates"][s["arena"]]["rows"]
                    actual = defaultdict(set)
                    for n, slots in trial.items():
                        for k, j in enumerate(slots):
                            if j:
                                actual[j].add((n, k))
                    equal = dict(actual) == physical
                probe = inspect(d, s) if equal else {}
                line = dict(round=i, seq=d["seq"], kind=stage, equal_to_endpoint=equal if stage == "upgrade" else None,
                            pending_at_end=len(row["pending"]), **probe)
                log.write(json.dumps(line, separators=(",", ":")) + "\n")
                for key in windows(i):
                    tag = key + "/" + stage
                    c = stats[tag]
                    c["selected"] += 1
                    c["endpoint_changed"] += not equal
                    if not probe:
                        continue
                    c["strict"] += 1
                    c["strict_multiple"] += probe["valid"] > 1
                    for k in ("beats_arena", "beats_controls", "same_target", "same_card",
                              "no_bystander_loss", "idle_better", "gpu_better"):
                        c[k] += probe[k]
                    for v, success in probe["outcomes"].items():
                        c["beyond_controls_" + v] += success
                    if probe["beats_controls"]:
                        c["best_" + probe["action"]] += 1
                        c["with_queue"] += bool(row["pending"])
                        jobs[tag].add(probe["target"])
                        if len(examples[tag]) < 3:
                            examples[tag].append(line)
        assert tick is None and next(scored, None) is None
    result = {k: dict(**counter, unique_beneficiaries=len(jobs[k]), examples=examples[k])
              for k, counter in stats.items()}
    write_json(out / "gate.json", dict(run=run.name, summaries=result,
                                      analyzer=digest(Path(__file__)),
                                      scores_sha256=digest(out / "scores.jsonl.gz")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    audit(opts.run, opts.out)
