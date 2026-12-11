"""Aligned process CPU counters and periodic memory and host CPU sampling."""

import statistics
import threading
import time

import psutil

MB = 1_000_000


def values(processes):
    rows = []
    for proc in processes:
        with proc.oneshot():
            usage = proc.cpu_times()
            memory = proc.memory_info()
            rows.append({"pid": proc.pid, "cpu_s": usage.user + usage.system, "rss": memory.rss,
                         "private_commit": getattr(memory, "private", None)})
    return rows


def host_cpu():
    c = psutil.cpu_times()
    # Windows adds IRQ/DPC fields, which overlap kernel time. Linux guest fields overlap user time.
    return sum(getattr(c, k, 0.0) for k in ("user", "system", "nice", "irq", "softirq")
               if k not in {"irq", "softirq"} or hasattr(c, "iowait"))


class Sampler:
    def __init__(self, processes, interval=0.25):
        self.processes = [psutil.Process(p) for p in processes]
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()
        self.thread = None
        self.failure = None

    def snap(self):
        rows = values(self.processes)
        private = [row["private_commit"] for row in rows]
        self.samples.append({"seconds_since_start": time.perf_counter() - self.start,
                             "parent_rss_mb": rows[0]["rss"] / MB,
                             "worker_rss_mb": [row["rss"] / MB for row in rows[1:]],
                             "process_tree_rss_mb": sum(row["rss"] for row in rows) / MB,
                             "private_commit_mb": sum(private) / MB if all(v is not None for v in private) else None,
                             "host_available_mb": psutil.virtual_memory().available / MB})
        return rows

    def begin(self):
        self.start = time.perf_counter()
        self.before = self.snap()
        self.before_host = host_cpu()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def poll(self):
        try:
            while not self.stop.wait(self.interval):
                self.snap()
        except (OSError, psutil.Error) as exc:
            self.failure = exc

    def end(self, elapsed, cpu_slots):
        self.stop.set()
        self.thread.join()
        if self.failure:
            raise RuntimeError("Process-tree sampling failed") from self.failure
        after = self.snap()
        host_delta = host_cpu() - self.before_host
        deltas = [max(0., b["cpu_s"] - a["cpu_s"]) for a, b in zip(self.before, after, strict=True)]
        cpu_s = sum(deltas)
        priv = [s["private_commit_mb"] for s in self.samples if s["private_commit_mb"] is not None]
        # USS endpoints supplement RSS and private commit but do not estimate a USS peak.
        try:
            end_uss = sum(proc.memory_full_info().uss for proc in self.processes) / MB
        except (psutil.Error, OSError, AttributeError):
            end_uss = None
        return {"cpu_seconds": cpu_s, "parent_cpu_seconds": deltas[0], "worker_cpu_seconds": deltas[1:],
                "cpu_utilization_pct": 100 * cpu_s / (elapsed * cpu_slots),
                "host_other_cpu_cores_avg": max(0., host_delta - cpu_s) / elapsed,
                "parent_rss_mb": max(s["parent_rss_mb"] for s in self.samples),
                "worker_rss_mb": max(sum(s["worker_rss_mb"]) for s in self.samples),
                "worker_peak_rss_by_worker_mb": [max(s["worker_rss_mb"][i] for s in self.samples)
                                                 for i in range(len(self.processes)-1)],
                "process_tree_rss_mb": statistics.fmean(s["process_tree_rss_mb"] for s in self.samples),
                "peak_memory_mb": max(s["process_tree_rss_mb"] for s in self.samples),
                "peak_private_commit_mb": max(priv) if priv else None, "end_tree_uss_mb": end_uss,
                "min_host_available_mb": min(s["host_available_mb"] for s in self.samples),
                "memory_poll_interval_s": self.interval, "memory_sample_count": len(self.samples)}
