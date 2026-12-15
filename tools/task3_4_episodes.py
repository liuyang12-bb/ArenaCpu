"""Stream Philly replays into one row per job, sparse transitions and run summaries.

Times ending in _option_s start at the first accepted retry, including that round.
Opportunities are scored candidates, even if not selected. The actual recovery
clock uses only committed placements. A later retry never resets either clock.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
import gzip
import json
from math import isclose, isfinite
from pathlib import Path
import shutil
from statistics import fmean, median
from tempfile import TemporaryDirectory

from task2_8_prepare import digest, read_json
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel, advance
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_history import INTERVAL, loads, observe, reference, tracking

RETRY = ("retry_only", "joint_retry", "admit", "recover", "combined")
KINDS = ("growth", "full_cards", "speedup", "partial_speed", "target_speed")


def opportunities(event):
    """A target-speed recovery crosses the threshold. A partial gain stays below it."""
    before, after = event["before"], event["after"]
    x, y, target = before["rate"], after["rate"], event["target_rate"]
    require(all(isfinite(v) and v > 0 for v in (x, y, target)), "Invalid scored rate")
    result = []
    if after["cards"] > before["cards"]:
        result.append("growth")
        if before["cards"] < event["requested"] <= after["cards"]:
            result.append("full_cards")
    if y > x * (1 + 1e-10):
        result.append("speedup")
        if y < target * (1 - 1e-10):
            result.append("partial_speed")
        elif x < target * (1 - 1e-10):
            result.append("target_speed")
    return result


def initial(run, job, model, logged):
    m = run.manifest
    finish, start = ((job[k] - run.origin) / INTERVAL for k in ("completion_time_s", "start_time_s"))
    require(finish.is_integer() and start.is_integer(), "Off-clock start or finish")
    row = dict(run=run.name, cpu=m["cpu"], seed=m["seed"], policy=m["policy"],
               skip_rounds=m["skip_rounds"], submission_rounds=m["rounds"], logged=logged,
               job=job["job"], model_key=job["model_key"], template=job["template"],
               requested=job["requested_gpus"], arrive_round=job["arrive_round"],
               first_start_round=int(start), completion_round=int(finish), jct_s=job["jct_s"],
               queue_s=job["queue_s"], run_s=0, changes=0, charge_s=0, first_charge_s=0,
               pauses=0, resumes=0, grows=0, shrinks=0, admissions=0, restarts=0,
               first_admission_round=None, **reference(job, model))
    for name in ("failed", "offers", "vetoes", "options", "selected", "credit_checks", "event_work_checks"):
        row[name] = 0 if logged else None
    row.update(first_failed_round=None, first_offer_round=None, first_offer_accepted=None,
               first_offer_rate=None, first_offer_cards=None, first_offer_wait_s=None,
               first_offer_restore_s=None, first_offer_wait_finish_s=None, first_offer_shrink_finish_s=None,
               first_veto_round=None, veto_to_first_start_s=None, veto_to_next_active_s=None, veto_jct_s=None)
    for kind in KINDS:
        row[f"first_{kind}_option_s"] = row[f"first_selected_{kind}_option_s"] = None
    return row


def option(row, event):
    """Keep candidates distinct from the final allocation at the end of the round."""
    start = row["first_admission_round"]
    if start is None:
        return []
    elapsed = (event["round"] - start) * INTERVAL
    require(elapsed >= 0 and isinstance(event["selected"], bool), "Invalid upgrade option")
    require(isclose(event["target_rate"], row["target_sps"], rel_tol=1e-9), "Speed target mismatch")
    row["options"] += 1
    row["selected"] += event["selected"]
    marks = []
    for kind in opportunities(dict(event, requested=row["requested"])):
        for prefix in (("", "selected_") if event["selected"] else ("",)):
            key = f"first_{prefix}{kind}_option_s"
            if row[key] is None:
                row[key] = elapsed
                marks.append(key)
    return marks


def decision(row, event):
    i = event["round"]
    kind = event["kind"]
    if kind == "option":
        marks = option(row, event)
        if marks or (event["selected"] and row["first_admission_round"] is not None):
            return dict(event, first=marks)
    elif kind == "failed":
        row["failed"] += 1
        if row["first_failed_round"] is None:
            row["first_failed_round"] = i
            return event
    elif kind == "offer":
        require(isinstance(event["accepted"], bool), "Invalid offer")
        require(isclose(event["target_rate"], row["target_sps"], rel_tol=1e-9), "Offer target mismatch")
        row["offers"] += 1
        if row["first_offer_round"] is None:
            row.update(first_offer_round=i, first_offer_accepted=event["accepted"],
                       first_offer_rate=event["after"]["rate"], first_offer_cards=event["after"]["cards"])
            for field in ("wait_s", "restore_s", "wait_finish_s", "shrink_finish_s"):
                row["first_offer_" + field] = (event.get("forecast") or {}).get(field)
        if not event["accepted"]:
            row["vetoes"] += 1
            if row["first_veto_round"] is None:
                row["first_veto_round"] = i
                # A restart veto can follow a previous start. Never infer negative waiting.
                if row["first_start_round"] >= i:
                    row["veto_to_first_start_s"] = (row["first_start_round"] - i) * INTERVAL
                row["veto_jct_s"] = row["jct_s"]
        return event
    else:
        raise ValueError(f"Unknown decision event {kind}")


def charge(item):
    return min(10 * sum(n[1] for n in item["nodes"]), 40) if item["changed"] else 0


def settle(credit, target, batch, old, new):
    """Accumulate missed target service, capped by work left. Paused jobs have new == old."""
    wanted = min(old * batch, target * INTERVAL)
    served = (old - new) * batch
    return max(0., credit + (wanted - served) / target)


def footprint(item, model, job):
    if item is None:
        return None
    # The committed node list includes any active CPU and memory reassignment.
    # A candidate's estimated equal shares are not the actual host budget.
    host_rate = model.limit(job, item["nodes"])
    effective = min(host_rate, item["gpu_samples_per_s"])
    require(isfinite(host_rate) and effective > 0 and
            isclose(effective, item["effective_samples_per_s"], rel_tol=1e-11, abs_tol=1e-11),
            f"{job['job']}: throughput disagrees with final host allocation")
    return dict(gpu=item["gpu"], cards=sum(n[1] for n in item["nodes"]), nodes=item["nodes"],
                rate=item["effective_samples_per_s"], gpu_rate=item["gpu_samples_per_s"], host_rate=host_rate)


def active(row, item, previous, i, track, resumed, model, job):
    """Return a transition only at a placement, quota, service or recovery change."""
    actions = []
    if previous is None:
        require(i == row["first_start_round"], "First start disagrees with job ledger")
        actions.append("start")
    elif resumed:
        row["resumes"] += 1
        actions.append("resume")
    row["run_s"] += INTERVAL
    if row["first_veto_round"] is not None and row["veto_to_next_active_s"] is None:
        row["veto_to_next_active_s"] = (i - row["first_veto_round"]) * INTERVAL
    if item["changed"]:
        row["changes"] += 1
        row["charge_s"] += charge(item)
        if previous is None:
            row["first_charge_s"] = charge(item)
        actions.append("reconfigure")
    if track is not None:
        old = track["cards_recovery_s"], track["speed_recovery_s"]
        observe(track, i, item, sum(n[1] for n in item["nodes"]), charge(item))
        for name, stored in zip(("cards", "speed"), old):
            if stored is None and track[name + "_recovery_s"] is not None:
                actions.append(name + "_recovery")
    if (not actions and item["nodes"] == previous["nodes"] and item["gpu"] == previous["gpu"]
            and item["gpu_samples_per_s"] == previous["gpu_samples_per_s"]
            and item["effective_samples_per_s"] == previous["effective_samples_per_s"]):
        return None
    before, after = footprint(previous, model, job), footprint(item, model, job)
    if before:
        if after["cards"] != before["cards"]:
            flag = "grow" if after["cards"] > before["cards"] else "shrink"
            actions.append(flag)
            row[flag + "s"] += 1
        if after["gpu"] != before["gpu"]:
            actions.append("gpu_change")
        if after["nodes"] != before["nodes"]:
            actions.append("placement_or_quota")
    return dict(job=row["job"], round=i, kind="active", actions=actions,
                remaining_iterations=item["remaining_iterations"], before=before, after=after,
                rate_gain=after["rate"] - before["rate"] if before else None, charge_s=charge(item))


def follow(run, model, rounds, admissions, events, write):
    """Merge sorted streams by round. Only last active configurations stay in memory."""
    logged = events is not None
    rows = {k: initial(run, job, model, logged) for k, job in run.jobs.items()}
    finishing = defaultdict(list)
    for key, row in rows.items():
        finishing[row["completion_round"]].append(key)
    admitted, event = next(admissions, None), next(events, None) if logged else None
    tracks, previous, paused = {}, {}, set()
    left = {k: float(j["input_iter"]) for k, j in run.jobs.items()}
    credit = {}

    def emit(record):
        key = record["job"]
        data = dict(record, interval_start_s=run.origin + record["round"] * INTERVAL)
        if key in credit:
            data["accounted_credit_s"] = credit[key]
        write(data)

    count = 0
    for state in rounds:
        i = state["round"]
        require(i == count and state["interval_start_s"] == run.origin + i * INTERVAL, "Broken round clock")
        count += 1
        for key in finishing.pop(i, []):
            require(key in previous and key not in paused and left[key] == 0, f"{key}: invalid completion")
            emit(dict(round=i, job=key, kind="complete", remaining_iterations=0,
                      before=footprint(previous.pop(key), model, run.jobs[key]), jct_s=rows[key]["jct_s"],
                      queue_s=rows[key]["queue_s"], charge_total_s=rows[key]["charge_s"]))
            credit.pop(key, None)
        accepted = Counter()
        while admitted is not None and admitted["round"] == i:
            key = admitted["job"]
            row = rows[key]
            require(row["arrive_round"] <= i < row["completion_round"] and
                    admitted["requested"] == row["requested"], "Admission mismatch")
            row["admissions"] += 1
            row["restarts"] += admitted["restart"]
            if key not in tracks:
                tracks[key] = tracking(admitted, run.jobs[key], model, 1)
                row["first_admission_round"] = i
                credit[key] = 0.
            accepted[key, admitted["restart"]] += 1
            emit(dict(admitted, kind="admission", remaining_iterations=left[key]))
            admitted = next(admissions, None)
        while event is not None and event["round"] == i:
            key = event["job"]
            row = rows[key]
            require(row["arrive_round"] <= i < row["completion_round"], "Decision outside job lifetime")
            require(isclose(event["remaining_iterations"], left[key], rel_tol=1e-12, abs_tol=1e-8),
                    f"{run.name} {key} round {i}: event remaining work mismatch")
            row["event_work_checks"] += 1
            if event["kind"] == "option":
                # Check every scored option, including non-selected and non-exported ones.
                require(key in credit and isclose(event["credit_s"], credit[key], rel_tol=1e-11, abs_tol=1e-8),
                        f"{run.name} {key} round {i}: recovery credit mismatch")
                row["credit_checks"] += 1
            result = decision(row, event)
            if event["kind"] == "offer" and event["accepted"]:
                accepted[event["job"], event["restart"]] -= 1
            if result:
                emit(result)
            event = next(events, None)
        require(not logged or not any(accepted.values()), "Accepted offers and admissions differ")
        for key in state["pending"]:
            job = run.jobs[key]
            if key in previous and key not in paused:
                prev = previous[key]
                emit(dict(round=i, job=key, kind="pause", before=footprint(prev, model, job),
                          remaining_iterations=left[key]))
                rows[key]["pauses"] += 1
                paused.add(key)
            if key in credit:
                credit[key] = settle(credit[key], rows[key]["target_sps"], job["batch"], left[key], left[key])
        for item in state["running"]:
            key = item["job"]
            job = run.jobs[key]
            old = left[key]
            if not old > 0 or not isclose(item["remaining_iterations"], old, rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError(f"{run.name} {key} round {i}: execution remaining work mismatch")
            result = active(rows[key], item, previous.get(key), i, tracks.get(key), key in paused, model, job)
            if result:
                emit(result)
            # The next round's decisions see service delivered in this interval.
            rate = item["effective_samples_per_s"] / job["batch"]
            left[key] = advance(old, rate, INTERVAL, charge(item))[0]
            if key in credit:
                credit[key] = settle(credit[key], rows[key]["target_sps"], job["batch"], old, left[key])
            previous[key] = item
            paused.discard(key)
    require(count == run.metrics["rounds"] and not finishing and not previous and
            admitted is None and event is None, "Unfinished history or unordered input")
    for key, row in rows.items():
        job = run.jobs[key]
        require(row["run_s"] + row["queue_s"] == row["jct_s"] and row["changes"] == job["changes"]
                and row["pauses"] == row["resumes"], f"{key}: inconsistent execution ledger")
        track = tracks.get(key)
        for field in ("admitted_cards", "admitted_gpu", "first_active_delay_s", "first_cards", "first_gpu",
                      "first_speed_ratio", "cards_recovery_s", "speed_recovery_s", "peak_cards",
                      "peak_speed_ratio", "final_cards", "final_speed_ratio", "post_run_s", "below_cards_s",
                      "below_speed_s", "post_changes", "post_charge_s"):
            row[field] = track[field] if track else None
        if track:
            require(track["post_run_s"] > 0, "Admission with no subsequent execution")
    return list(rows.values())


def summarize(rows):
    out = {k: rows[0][k] for k in ("run", "cpu", "seed", "policy", "logged", "skip_rounds", "submission_rounds")}
    direct = [r for r in rows if r["admissions"]]
    out.update(jobs=len(rows), admitted_jobs=len(direct))
    for key in ("admissions", "restarts", "pauses", "resumes", "grows", "shrinks", "charge_s", "changes",
                "failed", "offers", "vetoes", "options", "selected", "credit_checks", "event_work_checks"):
        out[key] = sum(r[key] for r in rows) if rows[0][key] is not None else None
    for key in ("cards", "speed"):
        delays = [r[key + "_recovery_s"] for r in direct if r[key + "_recovery_s"] is not None]
        out[key + "_recovered"] = len(delays)
        out[key + "_never"] = len(direct) - len(delays)
        out[key + "_median_s"] = median(delays) if delays else None
    for kind in KINDS:
        metric = "cards" if kind in ("growth", "full_cards") else "speed"
        offered = [r for r in direct if r[f"first_{kind}_option_s"] is not None]
        out[kind + "_jobs"] = len(offered) if out["logged"] else None
        out[kind + "_median_s"] = median(r[f"first_{kind}_option_s"] for r in offered) if offered else None
        out[kind + "_selected_jobs"] = (sum(r[f"first_selected_{kind}_option_s"] is not None for r in offered)
                                       if out["logged"] else None)
        out[kind + "_before_or_at_recovery"] = (sum(r[metric + "_recovery_s"] is None or
                r[f"first_{kind}_option_s"] <= r[metric + "_recovery_s"] for r in offered) if out["logged"] else None)
        out[kind + "_never_recovered"] = (sum(r[metric + "_recovery_s"] is None for r in offered)
                                          if out["logged"] else None)
    vetoed = [r for r in rows if r["vetoes"]]
    out["vetoed_jobs"] = len(vetoed) if out["logged"] else None
    for field in ("veto_to_first_start_s", "veto_to_next_active_s", "veto_jct_s"):
        values = [r[field] for r in vetoed if r[field] is not None]
        out["mean_" + field] = fmean(values) if values else None
    return out


def replay(args):
    path, scratch = args
    run = load_run(path)
    m = run.manifest
    retry = m["policy"] in RETRY
    logged = retry and not m.get("shadow", False)
    require((path / "admissions.jsonl").is_file() == retry and
            (path / "events.jsonl.gz").is_file() == logged, "Unexpected replay event files")
    require(m["catalog_sha256"] == digest(CATALOG) and m["overhead"] == "arena", "Changed execution model")
    model = HostModel(read_json(CATALOG), "share", m["cpu"], m["ram"], m["input_map"])
    with ExitStack() as stack:
        stream = stack.enter_context(gzip.open(path / "rounds.jsonl.gz", "rb"))
        def records(name):
            p = path / name
            raw = gzip.open(p, "rb") if p.suffix == ".gz" else p.open("rb")
            return map(loads, stack.enter_context(raw))

        admissions = records("admissions.jsonl") if retry else iter(())
        events = records("events.jsonl.gz") if logged else None
        sink = stack.enter_context(scratch.open("wb"))
        output = stack.enter_context(gzip.GzipFile(fileobj=sink, mode="wb", filename="", mtime=0, compresslevel=3))

        def emit(record):
            output.write((json.dumps(dict(record, run=run.name), separators=(",", ":"), allow_nan=False)
                          + "\n").encode())

        rows = follow(run, model, map(loads, stream), admissions, events, emit)
    print(run.name, len(rows), "jobs traced", flush=True)
    return sorted(rows, key=lambda r: r["job"])


def analyze(runs, out, workers=1):
    paths = sorted(p for p in runs.iterdir() if p.is_dir())
    require(paths and workers > 0, "Specify completed runs and positive workers")
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    with TemporaryDirectory(dir=out) as tmp, ExitStack() as stack:
        parts = [(p, Path(tmp) / (p.name + ".gz")) for p in paths]
        mapper = map
        if workers > 1:
            mapper = stack.enter_context(ProcessPoolExecutor(max_workers=min(workers, len(paths)))).map
        with (Path(tmp) / "episodes.csv").open("w", encoding="utf-8", newline="") as f, \
                (Path(tmp) / "transitions.jsonl.gz").open("wb") as merged:
            for rows, (_, part) in zip(mapper(replay, parts), parts, strict=True):
                if not summaries:
                    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                summaries.append(summarize(rows))
                # Standard gzip streams can contain multiple ordered members, one per replay.
                with part.open("rb") as source:
                    shutil.copyfileobj(source, merged)
        write_csv(Path(tmp) / "episode_summary.csv", summaries)
        for name in ("episodes.csv", "transitions.jsonl.gz", "episode_summary.csv"):
            (Path(tmp) / name).replace(out / name)
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    analyze(**vars(args))


if __name__ == "__main__":
    main()
