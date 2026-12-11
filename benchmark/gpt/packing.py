"""Pack token spans across document boundaries into fixed-length sequences."""

import numpy as np


def construct(ids, offset, count):
    span = np.asarray(ids[offset:offset + count], dtype=np.int32)
    if span.shape != (count,):
        raise ValueError("Online and preprocessed token spans disagree")
    return span


def pack(spans, sequence_len):
    return np.concatenate(spans).reshape(-1, sequence_len)
