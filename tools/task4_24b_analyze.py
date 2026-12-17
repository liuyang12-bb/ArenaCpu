"""Rebuild the Task 4.24B CPU contention measurements from the per-reader timing log."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import fmean, median

from task4_24b_measure import OUT, ROOT, NS, BATCH, SIZES, LEVELS, calibration, matrix, read, sha, check


def fmt(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def parse(source, smoke=False):
    done = read(source / "complete.json")
    path = source / "trials.jsonl"
    plan = read(source / "plan.json")
    check(done["plan"] == sha(source / "plan.json") and sha(path) == done["trials"], "raw log changed")
    check(all(sha(ROOT / f) == h for f, h in plan["inputs"].items()), "source mismatch")
    expected = [list(v) for v in matrix(smoke)]
    check(plan["cases"] == expected and plan["batch"] == BATCH and plan["smoke"] == smoke
          and done["count"] == len(expected), "protocol drift")
    clocks = {k: v[0] for k, v in calibration().items()}
    check(plan["clocks"] == clocks, "calibration drift")
    cpu = plan["cpu"]
    group = next(g for g in plan["groups"] if cpu in g)
    check(plan["controller"] not in group, "shared controller")
    by_index, trials, seen, readers = {}, [], {}, []
    end = 0
    for case, line in zip(expected, path.read_bytes().splitlines(), strict=True):
        rec = json.loads(line)
        block, pipe, k, n = case
        check([rec[t] for t in ("block", "pipe", "k", "n")] == case and rec["cpu"] == cpu, "case identity")
        check(rec["start"] > end and len(rec["ranks"]) == k, "timing overlap")
        key = block, "text" if pipe in ("online", "tokens") else pipe
        check(seen.setdefault(key, rec["content"]) == rec["content"], "data shape or transforms drift")
        now = []
        for rank, r in enumerate(rec["ranks"]):
            check(r["rank"] == rank and by_index.setdefault(rank, r["pid"]) == r["pid"]
                  and r["affinity"] == [cpu] and r["n"] == n // k and r["n"] % BATCH == 0,
                  "incomplete reader")
            check(r["warm_wall_ns"] >= plan["warm_ns"] and r["warm_n"] >= BATCH
                  and r["warm_n"] % BATCH == r["hold_n"] % BATCH == 0, "preheat or tail coverage")
            check(rec["start"] <= r["entered"] < r["end"] and (r["cpu_ns"] > 0 or smoke), "bad CPU timing")
            wall = (r["end"] - rec["start"]) / NS
            cpu_s = r["cpu_ns"] / NS
            share = cpu_s / wall
            rate = r["n"] / wall
            check(smoke or cpu_s <= wall + .032, "invalid share")
            now.append(dict(block=block, pipe=pipe, k=k, rank=rank, pid=r["pid"], cpu=cpu, n=r["n"],
                            warm_n=r["warm_n"], warm_s=r["warm_wall_ns"] / NS, warm_cpu_s=r["warm_cpu_ns"] / NS,
                            dispatch_ms=(r["entered"] - rec["start"]) / 1e6, cpu_s=cpu_s, wall_s=wall,
                            measured_share=share, rate=rate, hold_n=r["hold_n"], measured_pred=clocks[pipe]*share,
                            ratio_measured=rate/(clocks[pipe]*share) if share else None))
        end = max(r["end"] for r in rec["ranks"])
        check(rec["wall_ns"] == end - rec["start"], "elapsed")
        readers.extend(now)
        if smoke:
            continue
        group_rate = n * NS / rec["wall_ns"]
        speed = fmean(r["rate"] for r in now)
        predicted = clocks[pipe] / k
        shares = [r["measured_share"] for r in now]
        trials.append(dict(block=block, pipe=pipe, k=k, n=n, clock=clocks[pipe], ideal_share=1/k,
                           measured_share=fmean(shares), min_share=min(shares), max_share=max(shares),
                           sum_share=sum(shares), per_reader_rate=speed, group_rate=group_rate,
                           model_pred=predicted, ratio_model=speed/predicted, ratio_group=group_rate/clocks[pipe],
                           ratio_measured=fmean(r["ratio_measured"] for r in now),
                           ape_model_pct=abs(predicted/speed-1)*100,
                           ape_measured_pct=fmean(abs(1/r["ratio_measured"]-1)*100 for r in now),
                           group_wall_s=rec["wall_ns"]/NS, cpu_s=sum(r["cpu_s"] for r in now),
                           hold_n=sum(r["hold_n"] for r in now),
                           sibling_busy_pct=sum(rec["load"][x] for x in group if x != cpu),
                           controller_busy_pct=rec["load"][plan["controller"]]))
    check(len(by_index) == len(set(by_index.values())) == (2 if smoke else max(LEVELS)), "worker count")
    check(len(set(seen.values())) == len(seen), "duplicate data across repetitions")
    if smoke:
        return [], readers
    solo = {(r["block"], r["pipe"]): r["per_reader_rate"] for r in trials if r["k"] == 1}
    for r in trials:
        local = solo[r["block"], r["pipe"]] / r["k"]
        speed = r["per_reader_rate"]
        r.update(local_pred=local, ratio_local=speed/local, ape_local_pct=abs(local/speed-1)*100,
                 ratio_group_local=r["group_rate"]/(local*r["k"]))
    for r in readers:
        local = solo[r["block"], r["pipe"]] / r["k"]
        r.update(model_pred=clocks[r["pipe"]]/r["k"], local_pred=local,
                 ratio_model=r["rate"]*r["k"]/clocks[r["pipe"]], ratio_local=r["rate"]/local)
    return trials, readers


def aggregate(trials):
    groups = defaultdict(list)
    for r in trials:
        groups[r["pipe"], r["k"]].append(r)
    summary = []
    for p in SIZES:
        for k in LEVELS:
            rows = groups[p, k]
            check(sorted(r["block"] for r in rows) == [1, 2, 3], "repeat count")
            med = {f: median(r[f] for r in rows) for f in rows[0] if f not in ("block", "pipe", "k")}
            span = {f + suffix: func(r[f] for r in rows)
                    for f in ("ratio_model", "ratio_local", "ratio_measured", "per_reader_rate", "group_rate")
                    for suffix, func in (("_min", min), ("_max", max))}
            summary.append(dict(pipe=p, k=k, blocks=3, **med, **span))
    return summary


def report(base, verify=False, smoke=False):
    path = base / ("smoke" if smoke else "measure")
    trials, readers = parse(path, smoke)
    if smoke:
        print("Smoke timing audit passed for", len(readers), "reader records. No performance claim.")
        return
    summary = aggregate(trials)
    check(len(trials) == 72 and len(readers) == 288 and len(summary) == 24, "matrix")
    reports = {"trial.csv": fmt(trials), "readers.csv": fmt(readers), "summary.csv": fmt(summary)}
    evidence = dict(measure_receipt=sha(path/"complete.json"), analysis=sha(Path(__file__)),
                    sha256={k: sha256(v).hexdigest() for k, v in reports.items()}, trials=len(trials),
                    readers=len(readers), samples=sum(t["n"] for t in trials),
                    cpu_seconds=sum(r["cpu_s"] for r in readers), group_seconds=sum(t["group_wall_s"] for t in trials))
    reports["audit.json"] = (json.dumps(evidence, indent=2, allow_nan=False) + "\n").encode()
    for name, payload in reports.items():
        f = base / name
        if verify or f.exists():
            check(f.read_bytes() == payload, "changed result " + str(f))
        else:
            f.write_bytes(payload)
    print(json.dumps(evidence))
    print("pipe k actual_share reader_rate group_rate observed/model observed/local observed/cpu_clock")
    for r in summary:
        print(r["pipe"], r["k"], *(round(r[f], 4) for f in ("measured_share", "per_reader_rate", "group_rate",
                                                           "ratio_model", "ratio_local", "ratio_measured")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    report(a.root, a.check, a.smoke)
