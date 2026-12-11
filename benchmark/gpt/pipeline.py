"""Timed GPT online or preprocessed batch construction."""

import time

import numpy as np

from .dataset import TextDataset
from .packing import construct, pack
from .tokenizer import encoding


class GPTPipeline:
    def __init__(self, config, data):
        self.online = config["scenario"] == "gpt_online"
        self.seq_len = config["sequence_length"]
        self.batch_size = config["batch_size"]
        self.dataset = TextDataset(data, self.online, config["random_seed"])
        self.enc = encoding(data / "gpt") if self.online else None

    def batch(self, batch_index, output):
        total = self.batch_size * self.seq_len
        clock = time.perf_counter_ns
        stages = {k: 0 for k in ("file_read", "utf8_decode", "tokenization", "sequence_construct", "sequence_packing", "batch_assembly")}
        t = clock()
        requested = list(self.dataset.spans(batch_index * total, total))
        stages["sequence_construct"] += clock() - t
        spans, encoded = [], 0
        for row, offset, count in requested:
            t = clock()
            payload = self.dataset.read(row)
            stages["file_read"] += clock() - t
            if self.online:
                t = clock()
                text = payload.decode("utf-8")
                stages["utf8_decode"] += clock() - t
                t = clock()
                ids = self.enc.encode_ordinary(text) + [self.enc.eot_token]
                stages["tokenization"] += clock() - t
                encoded += len(ids)
            else:
                ids = np.frombuffer(payload, dtype="<i4")
            if len(ids) != row[3]:
                raise ValueError("GPT-2 encoding differs from the prepared corpus index")
            t = clock()
            spans.append(construct(ids, offset, count))
            stages["sequence_construct"] += clock() - t
        t = clock()
        sequences = pack(spans, self.seq_len)
        stages["sequence_packing"] += clock() - t
        t = clock()
        np.copyto(output, sequences)
        stages["batch_assembly"] += clock() - t
        return stages, encoded

    def close(self):
        self.dataset.close()
