"""Same-logical-CPU contention in the frozen Task 4.8D PyTorch input path."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
import traceback

from task4_8d_measure import (ROOT, RAW, TEXT, Source, bind, check, pack, physical_groups, psutil,
                              read, recv, save, sha, sources, stamp)
from task4_9_model import CLOCKS, calibration

OUT = ROOT / "results/task4_24b"
SIZES = {"standard": 576, "augmix": 192, "online": 3072, "tokens": 12288}
LEVELS = (1, 2, 3, 4, 6, 8)
SEED = 424021
BATCH = 8
NS = 10**9


def matrix(smoke=False):
    if smoke:
        return [(1, pipe, 2, 16) for pipe in SIZES]
    cases = []
    for block in range(1, 4):
        group = [(block, p, k, n) for p, n in SIZES.items() for k in LEVELS]
        random.Random(SEED + block).shuffle(group)
        cases.extend(group)
    return cases


def assets(smoke):
    inventory = RAW / "jpeg_inventory.csv"
    old = sources(True)
    original = read(CLOCKS.with_name("plan.json"))
    check(sha(CLOCKS) == read(CLOCKS.with_name("complete.json"))["log"], "historical clocks")
    check(all(hashlib.sha256("\n".join(v).encode()).hexdigest() == original["photos"][k]
              for k, v in old.items()), "previous photo split")
    exclude = set(itertools.chain.from_iterable(old.values()))
    with inventory.open(encoding="utf-8-sig", newline="") as f:
        data = {r["sha256"]: r["relative_path"] for r in csv.DictReader(f)
                if r["split"] == "train"}
    keys = sorted(h for h, p in data.items() if p not in exclude)
    rng = random.Random(SEED)
    rng.shuffle(keys)
    paths = {}
    for block in range(2 if smoke else 4):
        n = 16 if smoke else 192 if block == 0 else SIZES["standard"]
        selected, keys = keys[:n], keys[n:]
        check(len(selected) == n, "insufficient images")
        paths[block] = [data[x] for x in selected]
        for x in selected:
            check(sha(RAW / "source" / data[x]) == x, "JPEG source integrity")
    for item in read(TEXT / "manifest.json")["encoding_files"]:
        name = hashlib.sha1(item["url"].encode(), usedforsecurity=False).hexdigest()
        check(sha(TEXT / ".tiktoken" / name) == item["sha256"], "GPT-2 vocabulary")
    return paths


class Sequence:
    """Repeat the fixed-size text pack, leaving Source.__getitem__ untouched."""
    def __init__(self, src, block, pipe, total):
        self.src, self.n = src, total
        self.period = 1024 if pipe in ("online", "tokens") else total
        src.config((block, pipe, "text" if pipe in ("tokens", "online") else "pair"), False, block, total)

    def __len__(self):
        return self.n

    def __getitem__(self, pos):
        return self.src[pos % self.period]


def batches(loader):
    while True:
        yield from loader


def collect(item, ids, marks):
    """Use the same image tap points or full token digest as 4.8D."""
    ids.extend(item[0].tolist())
    if item[2].ndim == 2:
        for a, b in zip(item[2].numpy(), item[1].numpy()):
            marks.append(hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest()[:16])
    else:
        for a, y in zip(item[2][:, :, ::32, ::32].numpy(), item[1].tolist()):
            marks.append(hashlib.sha256(a.tobytes()).hexdigest()[:16] + "-" + str(y))


def worker(conn, paths, initial_cpu):
    try:
        bind([initial_cpu])
        src = Source(paths)
        from torch.utils.data import DataLoader, DistributedSampler
        src.streams = {b: pack(SEED + b, 1024) for b in paths}
        process = psutil.Process()
        conn.send(("up", os.getpid()))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            case, rank, cpu, warm_ns = msg
            block, pipe, k, n = case
            bind([cpu])

            def stream(key, size):
                data = Sequence(src, key, pipe, size)
                sampler = DistributedSampler(data, num_replicas=k, rank=rank, shuffle=False, drop_last=True)
                return batches(DataLoader(data, sampler=sampler, batch_size=BATCH, num_workers=0, drop_last=True))

            warm = stream(0, len(paths[0]))
            conn.send("ready")
            check(conn.recv() == "warm", "warm-up command")
            w0 = time.perf_counter_ns()
            cw = time.process_time_ns()
            while True:
                collect(next(warm), [], [])
                if time.perf_counter_ns() - w0 >= warm_ns:
                    break
            warm_cpu = time.process_time_ns() - cw
            warm_wall, warm_n = time.perf_counter_ns() - w0, src.reads
            data = stream(block, n)
            ids, marks = [], []
            conn.send("warm")
            begin = conn.recv()
            wait = (begin - time.perf_counter_ns()) / NS
            if wait > 0:
                time.sleep(wait)
            entered = time.perf_counter_ns()
            c0 = time.process_time_ns()
            for _ in range(n // (k * BATCH)):
                collect(next(data), ids, marks)
            cpu_ns = time.process_time_ns() - c0
            end = time.perf_counter_ns()
            r = dict(rank=rank, pid=os.getpid(), warm_wall_ns=warm_wall, warm_cpu_ns=warm_cpu,
                     warm_n=warm_n, entered=entered, end=end, cpu_ns=cpu_ns, n=src.reads)
            conn.send("done")
            # Hold the offered load fixed for later finishers. Exclude these batches from timing.
            while not conn.poll():
                collect(next(data), [], [])
            check(conn.recv() == "stop", "stop")
            r.update(hold_n=src.reads - r["n"], affinity=process.cpu_affinity())
            conn.send((r, ids, marks))
    except BaseException:
        conn.send(("error", traceback.format_exc()))
        raise
    finally:
        conn.close()


def trial(case, pipes, cpu, warm_ns):
    b, p, k, n = case
    active = pipes[:k]
    for rank, c in enumerate(active):
        c.send((case, rank, cpu, warm_ns))
    check(all(recv(c) == "ready" for c in active), "not ready")
    for c in active:
        c.send("warm")
    check(all(recv(c) == "warm" for c in active), "warm-up")
    psutil.cpu_percent(percpu=True)
    begin = time.perf_counter_ns() + 100_000_000
    for c in active:
        c.send(begin)
    check(all(recv(c) == "done" for c in active), "work completion")
    load = psutil.cpu_percent(percpu=True)
    for c in active:
        c.send("stop")
    entries, signatures = [], {}
    period = 1024 if p in ("tokens", "online") else n
    for rank, c in enumerate(active):
        r, ids, marks = recv(c)
        expected = [i % period for i in range(rank, n, k)]
        check(r["rank"] == rank and r["affinity"] == [cpu] and r["n"] == n // k == len(marks)
              and ids == expected and r["warm_n"] > 0 and r["warm_wall_ns"] >= warm_ns, "reader identity")
        check(begin <= r["entered"] < r["end"] and r["cpu_ns"] >= 0, "reader clocks")
        for i, h in zip(ids, marks):
            check(signatures.setdefault(i, h) == h, "sample drift")
        r["sample_digest"] = hashlib.sha256(str((ids, marks)).encode()).hexdigest()
        entries.append(r)
    check(len(signatures) == min(n, period), "sample coverage")
    digest = hashlib.sha256(str(sorted(signatures.items())).encode()).hexdigest()
    return dict(block=b, pipe=p, k=k, n=n, cpu=cpu, start=begin, ranks=entries, content=digest, load=load,
                wall_ns=max(e["end"] for e in entries) - begin, at=stamp())


def run(out, smoke=False, cpu=None):
    seq = matrix(smoke)
    out.mkdir(exist_ok=True, parents=True)
    check(not any(out.iterdir()), "use a new output directory")
    paths = assets(smoke)
    allowed = psutil.Process().cpu_affinity()
    groups = physical_groups(allowed)
    baseline = psutil.cpu_percent(1.0, percpu=True)
    if cpu is None:
        cpu = min(groups, key=lambda g: (sum(baseline[t] for t in g), -g[0]))[0]
    check(cpu in allowed, "unavailable CPU")
    ctrl = next(g[0] for g in groups if cpu not in g)
    warm_ns = 100_000_000 if smoke else NS
    files = [Path(__file__), ROOT / "tools/task4_8d_measure.py", ROOT / "tools/task4_9_model.py",
             ROOT / "tools/task4_8d_transfer.py", ROOT / "tools/task4_10_policy.py",
             ROOT / "benchmark/common/affinity.py", ROOT / "benchmark/gpt/tokenizer.py",
             ROOT / "benchmark/prepare_data.py", RAW / "dataset.json", RAW / "jpeg_inventory.csv",
             TEXT / "manifest.json", CLOCKS]
    plan = dict(start=stamp(), python=sys.version, seed=SEED, smoke=smoke, cases=seq, warm_ns=warm_ns,
                cpu=cpu, controller=ctrl, groups=groups, ambient=baseline, batch=BATCH,
                available_bytes=psutil.virtual_memory().available,
                inputs={f.resolve().relative_to(ROOT).as_posix(): sha(f) for f in files},
                versions={k: version(k) for k in ("torch", "torchvision", "numpy", "pillow", "psutil", "tiktoken")},
                photos={k: hashlib.sha256("\n".join(v).encode()).hexdigest() for k, v in paths.items()},
                clocks={p: pair[0] for p, pair in calibration().items()})
    save(out / "plan.json", plan)
    ctx = mp.get_context("spawn")
    start = time.perf_counter()
    pipes, procs, seen = [], [], {}
    print("Start", plan["start"], "cpu", cpu, "controller", ctrl, "trials", len(seq), flush=True)
    try:
        for rank in range(max(row[2] for row in seq)):
            c, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, paths, groups[rank % len(groups)][0]), daemon=True)
            proc.start()
            child.close()
            pipes.append(c)
            procs.append(proc)
        for c, proc in zip(pipes, procs):
            check(recv(c) == ("up", proc.pid), "child process startup")
        bind([ctrl])
        print("Workers ready", round(time.perf_counter() - start, 2), flush=True)
        with (out / "trials.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for index, case in enumerate(seq, 1):
                record = trial(case, pipes, cpu, warm_ns)
                key = (case[0], "text" if case[1] in ("online", "tokens") else case[1])
                check(seen.setdefault(key, record["content"]) == record["content"], "content consistency")
                f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                f.flush()
                print(index, *case, "group/s", round(case[-1] * NS / record["wall_ns"], 2),
                      "CPU/wall", round(sum(r["cpu_ns"] for r in record["ranks"]) / record["wall_ns"], 3),
                      "elapsed", round(time.perf_counter() - start, 2), flush=True)
    finally:
        for c, proc in zip(pipes, procs):
            if proc.is_alive():
                try:
                    c.send(None)
                except OSError:
                    pass
        for c, proc in zip(pipes, procs):
            proc.join(15)
            c.close()
        bind(allowed)
    check(all(proc.exitcode == 0 for proc in procs), "nonzero worker exit")
    check(all(sha(ROOT / f) == h for f, h in plan["inputs"].items()), "source changed during run")
    save(out / "complete.json", dict(finish=stamp(), count=len(seq), seconds=time.perf_counter() - start,
                                     plan=sha(out / "plan.json"), trials=sha(out / "trials.jsonl")))


if __name__ == "__main__":
    mp.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.out or OUT / ("smoke" if args.smoke else "measure"), args.smoke, args.cpu)
