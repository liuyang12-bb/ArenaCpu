"""Task 4.14 paired comparisons with the archived 4.13 confirmation windows.

The default mode verifies raw files and exports a portable job ledger. --check
recomputes all statistics without either set of raw runs. --check-raw additionally
matches every file in the original and new completion manifests. Standard library only.
"""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path
import re

from task4_4_verify import INPUTS, ci, digest, draws, require, series
from task4_5_verify import TIMES, clocks, gain, metrics
from task4_13_stats import BASE as PARENT, estimates, read


BASE = PARENT.with_name("task4_14")
REFERENCE = ("S0", "Fixed", "Joint")
IDENTITY = ("scene", "group", "seed", "arm")
OUTCOMES = ("start_time_s", "completion_time_s", "changes", "debt_s",
            "remaining_iterations", "jct_s", "queue_s")
TEXT = {"job", "model_key", "family", "reference_device_key", "reference_source", "template"}
JOBS = [f"job_{n:03d}" for n in range(1, 321)]


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, strict=True)


def render(records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode()


def job_fields(row):
    return {k: row[k] if k in TEXT else json.loads(row[k]) for k in (*INPUTS, *OUTCOMES)}


def signature(jobs):
    return sha256(json.dumps([[j[k] for k in INPUTS] for j in jobs], allow_nan=False).encode()).hexdigest()


def cell(scene, group, seed, arm):
    return dict(run=f"{scene}_{group}_{seed}_{arm}", scene=scene, group=group, seed=seed, arm=arm)


def read_raw(folder, key, stamp, archived=False):
    """Validate the manifest against the protocol and the exact on-disk file set."""
    done = load(folder / "complete.json")
    files = done["files"]
    binding = "freeze_sha256" if archived else "protocol_sha256"
    require(done[binding] == stamp and {"jobs.json", "run.json"} <= files.keys()
            and "complete.json" not in files, f"Invalid completion manifest {folder}")
    actual = {x.relative_to(folder).as_posix() for x in folder.rglob("*") if x.is_file()}
    require(actual == set(files) | {"complete.json"}, f"Unexpected or missing files in {folder}")
    for name, expected in files.items():
        require(digest(folder / name) == expected, f"Changed file {folder / name}")
    meta = load(folder / "run.json")
    require(all(meta[k] == key[k] for k in IDENTITY) and folder.name == key["run"]
            and meta.get("protocol_sha256", stamp) == stamp, f"Wrong cell {folder}")
    jobs = sorted(load(folder / "jobs.json"), key=lambda r: r["job"])
    return meta["wall_seconds"], digest(folder / "complete.json"), jobs


def parent_ledger(raw):
    """Read authenticated 4.13 CSVs and optionally check all 96 raw confirmation runs."""
    blocks, runs, _, panels, seeds = read(PARENT, "confirm")
    root = PARENT / "confirm"
    audit = load(root / "audit.json")
    require(len(runs) == audit["replays"] == 96, "Incomplete 4.13 confirmation")
    ledger = defaultdict(list)
    for row in rows(root / "jobs.csv.gz"):
        ledger[row["run"]].append(job_fields(row))
    for scene, expected in audit["freeze"].items():
        require(digest(root / scene / "freeze.json") == expected, f"Changed freeze {scene}")
    for name, row in runs.items():
        scene, group, seed, arm = row["scene"], row["group"], int(row["seed"]), row["arm"]
        key = cell(scene, group, seed, arm)
        jobs = ledger[name]
        require(name == key["run"] and [j["job"] for j in jobs] == JOBS
                and signature(jobs) == row["inputs"] and all(
                    clocks(j) == blocks[scene, group, arm][seed, j["job"]] for j in jobs), name)
        if raw:
            wall, checksum, original = read_raw(root / scene / "runs" / name, key,
                                                audit["freeze"][scene], archived=True)
            require(checksum == row["complete_sha256"] and wall == float(row["wall_s"])
                    and [{k: j[k] for k in (*INPUTS, *OUTCOMES)} for j in original] == jobs,
                    f"4.13 raw and archived data differ for {name}")
    return runs, ledger, panels, seeds


def compare(cases, seeds, arms, blocks):
    samples = draws(len(seeds))
    summaries, comparisons, pairs = [], [], []
    for scene, group in cases:
        tags = dict(scene=scene, group=group)
        windows, boot = {}, {}
        for arm in arms:
            block = blocks[scene, group, arm]
            windows[arm] = [{k: v for k, v in block.items() if k[0] == seed} for seed in seeds]
            boot[arm] = series([list(w.values()) for w in windows[arm]], samples)
            summaries.append(dict(**tags, arm=arm, jobs=len(block), n_windows=len(seeds),
                                  **{k+"_s": v for k, v in metrics(block).items()}))
        for control in arms:
            if control == "Joint":
                continue
            key = dict(**tags, arm="Joint", control=control)
            row = dict(**key, **estimates(blocks[scene, group, "Joint"], blocks[scene, group, control]))
            per_seed = [dict(**key, seed=s, **estimates(x, y)) for s, x, y in
                        zip(seeds, windows["Joint"], windows[control], strict=True)]
            pairs.extend(per_seed)
            for k in TIMES:
                dist = [gain(a, b) for a, b in zip(boot["Joint"][k], boot[control][k], strict=True)]
                # Relative reductions with zero denominators stay undefined. Do
                # not silently drop undefined draws when computing the interval.
                row[k+"_lo"], row[k+"_hi"] = ci(dist)
                drops = [r[k+"_drop_pct"] for r in per_seed if r[k+"_drop_pct"] is not None]
                row[k+"_valid_windows"] = len(drops)
                row[k+"_min_window"] = min(drops, default=None)
                row[k+"_max_window"] = max(drops, default=None)
                row[k+"_win_windows"] = sum(r[k+"_s"] < r["control_"+k+"_s"] for r in per_seed)
            row.update(min_window=row["mean_jct_min_window"], max_window=row["mean_jct_max_window"],
                       win_windows=row["mean_jct_win_windows"],
                       over30_windows=sum(r["mean_jct_drop_pct"] > 30 for r in per_seed))
            comparisons.append(row)
    return {"arms.csv": summaries, "comparisons.csv": comparisons, "pairs.csv": pairs}


def compute(base, raw):
    stamp = digest(base / "protocol.json")
    spec = load(base / "protocol.json")
    cases, seeds, new = [tuple(c) for c in spec["cases"]], spec["seeds"], spec["arms"]
    arms = (*REFERENCE, *new)
    archived, originals, panels, available = parent_ledger(raw)
    require(cases and len(cases) == len(set(cases)) and set(cases) <= set(panels)
            and seeds and len(seeds) == len(set(seeds)) and set(seeds) <= set(available)
            and all(type(s) is int for s in seeds) and new
            and len(set(arms)) == len(arms) and all(re.fullmatch(r"[\w.-]+", a) for a in new),
            "Unpaired cases, seeds or arm names")
    expected = {cell(scene, g, s, a)["run"] for scene, g in cases for s in seeds for a in new}
    replay, entries = {}, defaultdict(list)
    if raw:
        require({p.name for p in (base / "runs").iterdir() if p.is_dir()} == expected,
                "Incomplete or extra baseline runs")
    else:
        audit = load(base / "audit.json")
        require(audit["protocol_sha256"] == stamp and audit["verified"], "Stale protocol or audit")
        for name in ("runs.csv", "jobs.csv.gz"):
            payload = (base / name).read_bytes()
            if name.endswith(".gz"):
                payload = gzip.decompress(payload)
            require(sha256(payload).hexdigest() == audit["uncompressed_sha256"][name], name)
        replay = {r["run"]: r for r in rows(base / "runs.csv")}
        for row in rows(base / "jobs.csv.gz"):
            if row["run"] in expected:
                entries[row["run"]].append(job_fields(row))

    blocks, runs, jobs = defaultdict(dict), [], []
    for scene, group in cases:
        for seed in seeds:
            reference = archived[cell(scene, group, seed, "S0")["run"]]["inputs"]
            for arm in arms:
                key = cell(scene, group, seed, arm)
                name = key["run"]
                if arm in REFERENCE:
                    record = archived[name]
                    wall, checksum, batch = float(record["wall_s"]), record["complete_sha256"], originals[name]
                elif raw:
                    wall, checksum, batch = read_raw(base / "runs" / name, key, stamp)
                else:
                    record = replay[name]
                    wall, checksum, batch = record["wall_s"], record["complete_sha256"], entries[name]
                require(isfinite(float(wall)) and float(wall) >= 0 and re.fullmatch("[a-f0-9]{64}", checksum)
                        and [j["job"] for j in batch] == JOBS and signature(batch) == reference,
                        f"Invalid metadata, job IDs or workload mismatch in {name}")
                block = {(seed, j["job"]): clocks(j) for j in batch}
                blocks[scene, group, arm].update(block)
                runs.append(dict(**key, source="4.13" if arm in REFERENCE else "4.14", jobs=len(batch),
                                 inputs=reference, **{k+"_s": v for k, v in metrics(block).items()},
                                 wall_s=wall, complete_sha256=checksum))
                jobs.extend({**key, **{k: j[k] for k in (*INPUTS, *OUTCOMES)}} for j in batch)
    tables = compare(cases, seeds, arms, blocks)
    tables.update({"runs.csv": runs, "jobs.csv.gz": jobs})
    data = {name: render(records) for name, records in tables.items()}
    require(digest(base / "protocol.json") == stamp, "Protocol changed during analysis")
    audit = dict(verified=True, protocol_sha256=stamp, parent_audit_sha256=digest(PARENT/"confirm/audit.json"),
                 parent_raw_checked_at_export=len(archived), reused_runs=len(runs)-len(expected),
                 new_runs=len(expected), runs=len(runs), executions=len(jobs),
                 bootstrap=dict(unit="paired window", seed=3301, draws=5000, interval="percentile"),
                 code={k: digest(Path(__file__).with_name(k+".py")) for k in
                       ("task4_14_stats", "task4_13_stats", "task4_4_verify", "task4_5_verify")},
                 uncompressed_sha256={k: sha256(v).hexdigest() for k, v in data.items()})
    data["audit.json"] = (json.dumps(audit, indent=2)+"\n").encode()
    return data, tables["comparisons.csv"]


def run(base, check=False, check_raw=False):
    data, results = compute(base, raw=not check or check_raw)
    for name, content in data.items():
        path = base / name
        if check or check_raw:
            payload = path.read_bytes()
            require((gzip.decompress(payload) if name.endswith(".gz") else payload) == content,
                    f"Changed {path}")
        else:
            path.write_bytes(gzip.compress(content, mtime=0) if name.endswith(".gz") else content)
    print("Joint vs control, reductions (%) in mean JCT / P95 JCT / mean queue")
    for row in results:
        print(row["scene"], row["group"], row["control"],
              *("n/a" if v is None else f"{v:.2f}" for v in
                (row[k+"_drop_pct"] for k in TIMES[:3])), f'{row["win_windows"]} JCT wins')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Recompute from portable ledgers only")
    mode.add_argument("--check-raw", action="store_true", help="Recompute and check raw replay files")
    args = parser.parse_args()
    run(args.base.resolve(), args.check, args.check_raw)
