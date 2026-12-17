"""Read-only verification of the paper tables from completion clocks and CPU timings.

Python 3.10+, standard library only. Run from any directory, or pass --root DIR
where DIR contains results/. No simulator, GPUs, benchmark inputs or network needed.
This verifies the reported statistics, not the scheduling decisions behind the clocks.
"""
import argparse
import csv
import gzip
import json
import math
import random
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

SCENE = dict(zip(("W1", "W2", "W3", "W4", "W5"),
                 ("w90-quad-250", "w90-quad-125", "w60-normal-250", "raw250", "norm250")))
METRICS = ("mean_jct", "p95_jct", "mean_queue", "mean_initial_wait")
BASELINES = ("S0", "SRTF-Tune", "Sia-MIP", "Gavel-TP", "AFS-L", "AFS-Host")
ABLATIONS = {"GQHA": "C", "GQCA": "H", "Fixed": "A", "GHCA": "Q", "QCA": "G+H", "GQ": "H+C+A"}
PANELS = {"main": ("a", 5, BASELINES), "ablation": ("c", 3, tuple(ABLATIONS)),
          "new_windows": ("d", 2, (*BASELINES, "Fixed")), "response": ("b_response", 2, BASELINES[:2])}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    result = {tuple(r.get(k, "Joint") for k in fields.split()): r for r in rows}
    require(len(result) == len(rows), f"Duplicate key in {path}")
    return result


def compare(row, **expected):
    for name, value in expected.items():
        actual = row[name]
        ok = actual == "" if value is None else math.isclose(float(actual), value, rel_tol=1e-10, abs_tol=1e-8)
        require(ok, f"{list(row.values())[:4]} {name}: found {actual!r}, recomputed {value}")


def gain(a, b):
    return 100 * (b - a) / b if b else None


def interval(values):
    # A zero denominator in any resample makes the ratio interval undefined.
    if None in values:
        return None, None
    ordered = sorted(values)
    return ordered[124], ordered[4874]


def outcomes(path, inputs, reference, panel):
    cells = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            scene, arm, seed, job = row["scene"], row["arm"], int(row["seed"]), row["job"]
            # Each pair must have the same work, arrival round and source profile.
            request = tuple(row[k] for k in ("arrive_round", "model_key", "batch", "input_iter",
                            "requested_gpus", "reference_device_key", "reference_seconds", "template"))
            key = ("quad" if scene.startswith("w90-quad-") else scene, seed, job)
            require(inputs.setdefault(key, request) == request, f"Unpaired input {key}")
            arrival = 300 * (1 + int(row["arrive_round"]))
            jct = int(row["completion_time_s"]) - arrival
            wait = int(row["queue_s"])
            first = int(row["start_time_s"]) - arrival
            compare(row, jct_s=jct, remaining_iterations=0, debt_s=0)
            block = cells[scene, arm, seed]
            require(job not in block and 0 <= first <= wait < jct and jct % 300 == wait % 300 == first % 300 == 0,
                    f"Invalid clock or duplicate {key}")
            block[job] = jct, wait, first, row["model_key"]
            if panel == "main" and arm == "Joint":
                reference[scene, seed, job] = block[job]
            if panel == "ablation" and arm == "Joint":
                require(reference[scene, seed, job] == block[job], "Shared Joint outcome changed")
    require(all(len(block) == 320 for block in cells.values()), "Incomplete window")
    return cells


def bootstrap(blocks, draws):
    # The first draw gives the pooled point estimate. For each repeat, merge
    # 8 complete windows. Find the nearest-rank P95 by summing cumulative counts.
    values = [sorted(t[0] for t in block) for block in blocks]
    ticks = sorted(set().union(*values))
    counts = [[bisect_right(block, t) for block in values] for t in ticks]
    result = defaultdict(list)
    for draw in draws:
        at = bisect_left(counts, 2432, key=lambda col: sum(col[i] for i in draw))
        result["p95_jct"].append(ticks[at])
    for field, col in (("mean_jct", 0), ("mean_queue", 1), ("mean_initial_wait", 2)):
        totals = [sum(t[col] for t in block) for block in blocks]
        result[field] = [sum(totals[i] for i in draw) / 2560 for draw in draws]
    return result


def verify_models(models, panel, scene, control, data):
    def group(arm):
        rows = defaultdict(list)
        for block in data[arm]:
            for t in block:
                rows[t[3]].append(t)
        return rows

    left, right = group("Joint"), group(control)
    for model, jobs in left.items():
        row = models.pop((panel, scene, control, model))
        n = len(jobs)
        compare(row, jobs=n)
        for m in METRICS[:3]:
            def value(items):
                if m == "p95_jct":
                    return sorted(t[0] for t in items)[math.ceil(.95*n)-1]
                return fmean(t[int(m == "mean_queue")] for t in items)
            a, b = value(jobs), value(right[model])
            compare(row, **{m+"_joint_s": a, m+"_control_s": b, m+"_drop_pct": gain(a, b)})
            if m == "mean_jct":
                compare(row, contribution_to_cluster_mean_saved_s=(b-a)*n/2560)


def verify_simulations(root):
    rng = random.Random(3301)
    draws = [range(8)] + [rng.choices(range(8), k=8) for _ in range(5000)]
    effects = index(root/"task4_24/effects.csv", "panel workload arm control")
    models = index(root/"task4_24/models.csv", "panel scene control model")
    inputs, reference, budget = {}, {}, {}
    for panel, (suffix, size, controls) in PANELS.items():
        folder = root/("task4_24"+suffix)
        cells = outcomes(folder/"jobs.csv.gz", inputs, reference, panel)
        local = index(folder/("comparisons.csv" if suffix == "d" else "summary.csv"), "scene arm control")
        require(len(cells) == size*(len(controls)+1)*8, f"Unexpected run count in {panel}")
        for w, scene in list(SCENE.items())[:size]:
            start = 62401 if suffix == "d" else (58001 if w in ("W4", "W5") else 53101)
            seeds = range(start, start+8)
            data = {a: [cells[scene, a, s].values() for s in seeds] for a in (*controls, "Joint")}
            for s in seeds:
                require(all(cells[scene, a, s].keys() == cells[scene, "Joint", s].keys() for a in controls),
                        f"Unmatched job set in {panel}/{scene}/{s}")
            stats = {a: bootstrap(blocks, draws) for a, blocks in data.items()}
            pairs = [("Joint", a) for a in controls]
            if suffix == "c":
                pairs.append(("GQCA", "QCA"))
            for arm, ctl in pairs:
                e = effects.pop((panel, w, arm, ctl))
                row = local.pop((scene, arm, ctl))
                compare(e, windows=8, jobs_per_arm=2560)
                if suffix == "c":
                    require(e["contrast"] == (ABLATIONS[ctl] if arm == "Joint" else "G|H=0"), "Ablation label")
                if suffix in ("a", "d"):
                    verify_models(models, panel, scene, ctl, data)
                saved = {}
                for m in METRICS:
                    x, y = stats[arm][m], stats[ctl][m]
                    gains = [gain(a, b) for a, b in zip(x, y)]
                    lo, hi = interval(gains[1:])
                    saved[m] = x[0] - y[0]
                    compare(e, **{m+"_arm_s": x[0], m+"_control_s": y[0], m+"_drop_pct": gains[0],
                                  m+"_lo": lo, m+"_hi": hi, m+"_zero_control_draws": gains[1:].count(None),
                                  m+"_saved_s": -saved[m]})
                    names = (("arm_"+m+"_s", "control_"+m+"_s", m+"_ci025", m+"_ci975")
                             if suffix in ("a", "c") else (m+"_joint_s", m+"_control_s", m+"_lo", m+"_hi"))
                    compare(row, **dict(zip(names, (x[0], y[0], lo, hi))), **{m+"_drop_pct": gains[0]})
                    if suffix == "d":
                        budget[w, ctl, m] = gains
                compare(e, mean_active_saved_s=saved["mean_queue"]-saved["mean_jct"],
                        mean_resume_saved_s=saved["mean_initial_wait"]-saved["mean_queue"])
        require(not local, f"Unexpected rows in {panel}")
        print(f"{panel}: verified {len(cells)} policy-window executions")
    require(not effects and not models, "Extra effects or model rows")
    contrast = index(root/"task4_24d/budget_contrast.csv", "control metric")
    for ctl in ("S0", "SRTF-Tune", "Fixed", "Sia-MIP", "AFS-Host"):
        for m in METRICS:
            a, b = budget["W1", ctl, m], budget["W2", ctl, m]
            delta = [y-x for x, y in zip(a, b)]
            lo, hi = interval(delta[1:])
            compare(contrast.pop((ctl, m)), beta250_drop_pct=a[0], beta125_drop_pct=b[0],
                    delta_pp=delta[0], ci025_pp=lo, ci975_pp=hi, windows=8)
    require(not contrast, "Extra budget rows")
    print("Verified 69 paired comparisons, 132 model rows and 20 budget contrasts")


def verify_cpu(folder):
    plan = json.loads((folder/"measure/plan.json").read_bytes())
    raw = (folder/"measure/trials.jsonl").read_bytes().splitlines()
    summary = index(folder/"summary.csv", "pipe k")
    require(len(raw) == len(plan["cases"]) == 72 and not plan["smoke"], "CPU matrix")
    runs = {}
    for case, line in zip(plan["cases"], raw):
        r = json.loads(line)
        block, pipe, k, n = case
        ranks = r["ranks"]
        require([r[m] for m in ("block", "pipe", "k", "n")] == case and len(ranks) == k, case)
        wall = [(u["end"]-r["start"])/1e9 for u in ranks]
        require(all(u["rank"] == i and u["affinity"] == [plan["cpu"]] and u["n"]*k == n
                    and u["warm_wall_ns"] >= plan["warm_ns"] and u["cpu_ns"] > 0 for i, u in enumerate(ranks)), case)
        rate = fmean(u["n"]/t for u, t in zip(ranks, wall))
        share = fmean(u["cpu_ns"]/1e9/t for u, t in zip(ranks, wall))
        runs[block, pipe, k] = (rate, n/max(wall), share)
    for pipe in ("standard", "augmix", "online", "tokens"):
        clock = plan["clocks"][pipe]
        for k in (1, 2, 3, 4, 6, 8):
            values = []
            for b in (1, 2, 3):
                speed, group, share = runs[b, pipe, k]
                solo = runs[b, pipe, 1][0]
                values.append(dict(per_reader_rate=speed, group_rate=group, measured_share=share,
                                   model_pred=clock/k, local_pred=solo/k, ratio_group_local=group/solo,
                                   ape_model_pct=100*abs(clock/k/speed-1), ape_local_pct=100*abs(solo/k/speed-1),
                                   ratio_local=speed*k/solo, ratio_model=speed*k/clock))
            compare(summary.pop((pipe, str(k))), blocks=3, clock=clock, ideal_share=1/k,
                    **{m: median(v[m] for v in values) for m in values[0]})
    require(not summary, "Extra CPU cells")
    print("Verified CPU throughput and prediction errors from 72 trials and 288 reader clocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root/"results"
    verify_cpu(root/"task4_24b")
    verify_simulations(root)
