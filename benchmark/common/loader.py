"""An ordered per-worker prefetch queue backed by a reusable shared tensor ring."""

from collections import Counter, deque
import contextlib
import math
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import time
import traceback

from .affinity import bind


def build(config, data):
    if config["workload"] == "wide_resnet":
        from benchmark.wide_resnet.pipeline import ImagePipeline
        return ImagePipeline(config, data)
    from benchmark.gpt.pipeline import GPTPipeline
    return GPTPipeline(config, data)


def worker_main(connection, name, shape, dtype, config, data, cpus):
    pipeline = shm = ring = None
    try:
        actual = bind(cpus)
        import numpy as np
        shm = SharedMemory(name=name, create=False)
        ring = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        pipeline = build(config, Path(data))
        connection.send(("ready", os.getpid(), actual))
        while (assignment := connection.recv()) is not None:
            batch_index, slot = assignment
            stages, encoded = pipeline.batch(batch_index, ring[slot])
            connection.send(("result", stages, encoded))
    except Exception:
        with contextlib.suppress(BrokenPipeError, OSError):
            connection.send(("error", traceback.format_exc()))
        raise
    finally:
        if pipeline is not None:
            pipeline.close()
        del ring
        if shm is not None:
            shm.close()
        connection.close()


class Loader:
    def __init__(self, config, data, cpus):
        self.cfg, self.data, self.cpus = config, data, cpus
        self.n = config["num_workers"]
        self.prefetch = config["prefetch_factor"]
        self.children, self.conns = [], []
        self.shm = self.ring = self.pipeline = None
        self.worker_affinities = []

    def __enter__(self):
        import numpy as np
        if self.cfg["workload"] == "wide_resnet":
            from benchmark.wide_resnet.benchmark import tensor_spec
        else:
            from benchmark.gpt.benchmark import tensor_spec
        shape, dtype = tensor_spec(self.cfg)
        self.slot_count = self.n * self.prefetch if self.n else 1
        ring_shape = (self.slot_count, *shape)
        self.buffer_bytes = math.prod(ring_shape) * np.dtype(dtype).itemsize
        try:
            if self.n == 0:
                self.ring = np.empty(ring_shape, dtype=dtype)
                self.pipeline = build(self.cfg, self.data)
            else:
                self.shm = SharedMemory(create=True, size=self.buffer_bytes)
                self.ring = np.ndarray(ring_shape, dtype=dtype, buffer=self.shm.buf)
                ctx = mp.get_context("spawn")
                for i in range(self.n):
                    parent, child = ctx.Pipe(duplex=True)
                    process = ctx.Process(target=worker_main, name=f"loader-{i}",
                                          args=(child, self.shm.name, ring_shape, dtype, self.cfg, str(self.data), self.cpus))
                    try:
                        process.start()
                    finally:
                        child.close()
                    self.children.append(process)
                    self.conns.append(parent)
                for i, process in enumerate(self.children):
                    _, pid, actual = self.receive(i, "ready")
                    if pid != process.pid or actual != self.cpus:
                        raise RuntimeError(f"Worker {i} did not verify the requested CPU affinity")
                    self.worker_affinities.append(actual)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def receive(self, i, expected):
        if not self.conns[i].poll(180.0):
            raise TimeoutError(f"No loader response from worker {i}")
        msg = self.conns[i].recv()
        if msg[0] != expected:
            raise RuntimeError(f"Unexpected loader response from worker {i}: {msg}")
        return msg

    @property
    def pids(self):
        return [os.getpid(), *(p.pid for p in self.children)]

    def phase(self, batch_start, seconds, min_batches, *, exact_batches=None):
        """Time from before the first issue through consumption of all issued batches."""
        budget = time.perf_counter() + seconds
        start = time.perf_counter()
        completions, sent, encoded, checksum = 0, 0, 0, 0.0
        totals = Counter()

        def want_more():
            if exact_batches is not None:
                return sent < exact_batches
            return sent < min_batches or time.perf_counter() < budget

        if not self.n:
            while want_more():
                stages, extra = self.pipeline.batch(batch_start + sent, self.ring[0])
                totals.update(stages)
                encoded += extra
                checksum += float(self.ring[0].flat[0]) + float(self.ring[0].flat[-1])
                sent += 1
                completions += 1
        else:
            pending = deque()

            def submit(worker, slot):
                nonlocal sent
                self.conns[worker].send((batch_start + sent, slot))
                pending.append((worker, slot))
                sent += 1

            for slot in range(self.slot_count):
                if want_more():
                    submit(slot % self.n, slot)
            while pending:
                worker, slot = pending.popleft()
                _, stages, extra = self.receive(worker, "result")
                totals.update(stages)
                encoded += extra
                checksum += float(self.ring[slot].flat[0]) + float(self.ring[slot].flat[-1])
                completions += 1
                if want_more():
                    submit(worker, slot)
        elapsed = time.perf_counter() - start
        if not completions or sent != completions:
            raise RuntimeError(f"Incomplete phase with {sent} issued and {completions} consumed batches")
        return {"batches": completions, "wall_time_seconds": elapsed,
                "stage_wall_seconds": {k: v * 1e-9 for k, v in sorted(totals.items())},
                "online_source_tokens_encoded": encoded, "output_checksum": checksum}

    def __exit__(self, *_):
        for conn in self.conns:
            with contextlib.suppress(BrokenPipeError, OSError, EOFError):
                conn.send(None)
        for conn in self.conns:
            conn.close()
        for proc in self.children:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3)
            proc.close()
        if self.pipeline is not None:
            self.pipeline.close()
        self.ring = None
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()
