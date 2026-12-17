"""Independent synthetic Task 4.7B windows under the frozen Task 4.6 design."""
from collections import Counter
from csv import DictReader
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
import task4_3_holdout as source
import task4_5_matrix as mq
import task4_6_matrix as parent

BASE = ROOT / "results/task4_7/holdout"
ARENA, SCENARIOS = parent.ARENA, parent.SCENARIOS
SEEDS = tuple(range(4801, 4809))
EXPECTED_CHANGES = {"moe_690M_256/a100": 12, "bert_760M_128/a100": 12, "wide_resnet_500M_256/a40": 12}


def history():
    """Cover the early pre-freeze experiments and earlier workload freeze manifests."""
    used = {2901, 2902, 2903, *range(3301, 3306), *range(3311, 3316)}
    hashes, synthetic = set(), {}
    # Descend only through historical experimental stages, never result ledgers
    # or new copies of 4.7 created by the current or subsequent replications.
    stack = [ROOT / "results" / f"task{major}_{minor}"
             for major, minors in ((3, range(4, 10)), (4, range(7))) for minor in minors]
    while stack:
        root = stack.pop()
        if not root.is_dir():
            continue
        stack.extend(p for p in root.iterdir() if p.name not in
                     {"runs", "logs", "inputs", "ledger_cache", "levels", "progress"} and p.is_dir())
        if not (root / "freeze.json").is_file():
            continue
        stage = read_json(root / "freeze.json")
        used.update(stage.get("seeds", []))
        for info in stage.get("inputs", {}).values():
            if "seed" in info:
                used.add(info["seed"])
            hashes.update(info[k] for k in ("trace_sha256", "raw_sha256") if k in info)
            if "duration_seed" in info:
                used.add(info["duration_seed"])
                used.update(info["assignment_seeds"])
                synthetic[info["seed"]] = info["jobs"]
    require(set(synthetic) == set(source.SEEDS + source.SHORT_SEEDS), "History missing synthetic windows")
    new = [k for s in SEEDS for k in (s, 430000 + s, s*10, s*10 + 1)]
    require(len(new) == len(set(new)) and used.isdisjoint(new), "Previously used random stream")
    return sorted(used), hashes, synthetic


def duration_hash(seconds):
    return source.fingerprint(source.encoded(seconds))


def check_transform(seed, original, blobs, meta, rates):
    """Independently check that the 4.6 repair changes only the unsupported widths."""
    raw, nodes, labels, _ = original
    limits = dict(nodes.values())
    rows = list(DictReader(StringIO(blobs[source.TRACE].decode("utf8"))))
    changed = Counter()
    cost = 0
    for prior, row in zip(raw, rows, strict=True):
        key = parent.model(prior) + "/" + prior["gpu_type"]
        resize = prior["num_gpu"] == "4" and key in EXPECTED_CHANGES
        if resize:
            changed[key] += 1
        require(row == (dict(prior, num_gpu="2") if resize else prior), "Job or clock was changed")
        n, gpu = int(row["num_gpu"]), row["gpu_type"]
        width = min(n, limits[gpu])
        h = n // width
        require(h*width == n and rates[parent.model(row)][f"{h}_{gpu}_{h}_n_{width}_d"][1],
                "Inexact requested configuration")
        ms = source.audit37.reference_ms(rates, limits, row["model_name"], int(row["batch_size"]), gpu, n)
        cost += n * ms * (int(row["num_iteration"]) // 5)
    ids = {r["job_id"] for r in rows}
    require(ids == set(labels) == {f"syn43-{seed}-{i:03}" for i in range(320)} and
            changed == meta["changed_requests"] == EXPECTED_CHANGES and meta["cost_gpu_ms"] == cost and
            meta["realized_load"] == cost / (128 * 300000 * meta["rounds"]) and
            meta["reference_fallback"] == 0 and meta["cards"] == {"1": 96, "2": 164, "4": 60},
            "Incorrect 4.7B workload transformation")
    return ids, duration_hash([int(r["deadline"]) - int(r["submission_time"]) for r in rows])


def prepare(base=BASE, arena=ARENA, create=False):
    """Write or reconstruct all eight windows. Never use a scheduler output for selection."""
    base, arena = Path(base), Path(arena)
    if create:
        require(not any((base / p).exists() for p in ("inputs", "levels", "provenance.json")),
                "Use a fresh holdout directory")
    used, hashes, synthetic = history()
    parent_file = parent.BASE / "freeze.json"
    old = read_json(parent_file)
    original_file = source.BASE / "freeze.json"
    reference = read_json(original_file)
    oracle, rates = parent.load_rates(arena, parent.ORACLE)
    require(oracle == old["oracle"] and parent.code(old["modules"]) == old["modules"] and
            digest(Path(source.__file__)) == reference["holdout_sha256"], "Historical code or data changed")
    seen_ids = {f"syn43-{s}-{i:03}" for s, n in synthetic.items() for i in range(n)}
    values = sorted(int(row["duration"]) for row in parent.source_rows(arena / "traces" / source.CLOCK)
                    if row["num_gpu"] in ("1", "2", "4"))
    sequences = set()
    for s, n in synthetic.items():
        rng = Random(430000+s)
        sequences.add(duration_hash([source.interpolate(values, rng.randrange(source.SCALE)) for _ in range(n)]))
    inputs, levels, durations = {}, {}, {}
    # The old generator writes the pre-repair rows. Keep them only for an
    # independent Fraction-based check and never overwrite the frozen sources.
    with TemporaryDirectory(prefix="arena47_") as tmp:
        intermediate = Path(tmp)
        with patch.object(source, "settings", lambda _: (SEEDS, 320)):
            plan = source.build(intermediate, arena, create=True)
        require(plan["source_audit"] == reference["source_audit"] and plan["clock"] == "continuous"
                and plan["jobs"] == 320 and plan["seeds"] == list(SEEDS), "Changed duration source")
        originals = source.check_inputs(intermediate, arena, oracle, None, rates, plan)
        for seed in SEEDS:
            name = f"m30_l3_s{seed}"
            before = plan["inputs"][name]
            blobs, info = parent.transform(intermediate/"inputs"/name, before, rates)
            ids, sequence = check_transform(seed, originals[seed], blobs, info, rates)
            fingerprints = {info["trace_sha256"], info["raw_sha256"], info["parent_trace_sha256"]}
            require(not ids & seen_ids and not fingerprints & hashes and sequence not in sequences,
                    "Repeated synthetic job IDs, workload or duration sequence")
            seen_ids.update(ids)
            sequences.add(sequence)
            hashes.update(fingerprints)
            durations[str(seed)] = sequence
            dest = base / "inputs" / name
            inputs[name] = info
            blobs["meta.json"] = source.encoded(info)
            if create:
                dest.mkdir(parents=True)
                for key, data in blobs.items():
                    (dest / key).write_bytes(data)
            require(set(blobs) == {p.name for p in dest.iterdir()} and
                    all((dest / k).read_bytes() == v for k, v in blobs.items()), "Input drift")
            for scenario in SCENARIOS:
                path = base / "levels" / f"{scenario}_s{seed}.json"
                priorities = mq.generate(scenario, seed)
                if create:
                    write_json(path, priorities)
                require(read_json(path) == priorities and
                        Counter(priorities.values()) == dict(enumerate(mq.COUNTS[scenario], 1)),
                        "Incorrect priority labels")
                levels[path.name] = digest(path)
    require(set(inputs) == {p.name for p in (base / "inputs").iterdir()} and
            set(levels) == {p.name for p in (base / "levels").iterdir()}, "Unexpected workload artifacts")
    provenance = dict(seeds=list(SEEDS), jobs_per_window=320, synthetic_jobs=8*320,
                      calibration=plan["source_audit"], duration_sequence_sha256=durations,
                      source_freeze_sha256=digest(original_file), parent_freeze_sha256=digest(parent_file),
                      historical_seeds_and_streams=used, previous_synthetic_jobs=sum(synthetic.values()),
                      overlapping_streams=0, overlapping_job_ids=0, repeated_duration_sequences=0,
                      clock_origin_s=300, retime_after_repair=False, changed_requests_per_window=36,
                      selection="All eight fixed seeds. Shared empirical duration calibration. "
                                "Individual simulated durations may repeat.")
    if create:
        write_json(base / "provenance.json", provenance)
    require(read_json(base / "provenance.json") == provenance, "Source audit changed")
    return inputs, levels
