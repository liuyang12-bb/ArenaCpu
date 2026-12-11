"""Indexed real WikiText text and offline int32 token records."""

from bisect import bisect_right
import json
from itertools import accumulate
import random


class TextDataset:
    def __init__(self, data, online, seed):
        base = data / "gpt"
        self.online = online
        self.index = json.loads((base / "offsets.json").read_text(encoding="utf-8"))
        random.Random(seed).shuffle(self.index)
        self.ends = list(accumulate(row[3] for row in self.index))
        self.total_tokens = self.ends[-1]
        self.handle = (base / ("text.utf8" if online else "tokens.i32")).open("rb")

    def spans(self, token_index, count):
        """Describe one contiguous cyclic span in a fixed shuffled document order."""
        position = token_index % self.total_tokens
        while count:
            i = bisect_right(self.ends, position)
            offset = position - (self.ends[i - 1] if i else 0)
            n = min(count, self.index[i][3] - offset)
            yield self.index[i], offset, n
            position = (position + n) % self.total_tokens
            count -= n

    def read(self, row):
        offset, size = (row[0], row[1]) if self.online else (row[2] * 4, row[3] * 4)
        self.handle.seek(offset)
        data = self.handle.read(size)
        if len(data) != size:
            raise IOError("Truncated text/token input")
        return data

    def close(self):
        self.handle.close()
