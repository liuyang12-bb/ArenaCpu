"""CRS fork, ownership and index conformance without importing GPU packages."""

from collections import Counter
import copy
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_0_fast import IndexedCRS


def fixture():
    return {n: {str(i): {"type": kind, "used_job_id": "", "status": "IDLE"}
                for i in range(width)} for n, kind, width in
            (("node_2", "a40", 2), ("node_11", "a40", 2),
             ("node_10", "a100", 4), ("node_23", "v100", 16))}


class SnapshotTests(unittest.TestCase):
    def test_fork_keeps_retained_writers_isolated(self):
        table = IndexedCRS(fixture())
        slot = table["node_2"]["0"]
        slot["used_job_id"] = "j"
        slot["status"] = "USED"
        other = table.fork()
        slot["used_job_id"] = "other"
        self.assertEqual(other.locations("j"), ("node_2",))
        self.assertEqual(table.locations("j"), ())
        other["node_2"]["0"]["status"] = "IDLE"
        other.refresh()
        self.assertEqual(table.totals["a40"], 3)
        self.assertEqual(other.totals["a40"], 4)
        self.assertEqual(other.locations("j"), ("node_2",))

    def test_preserves_insertion_order_for_mixed_and_released_nodes(self):
        table = IndexedCRS(fixture())
        for n in reversed(list(table)):
            table[n]["1"]["used_job_id"] = "j"
            table.refresh()
        self.assertEqual(table.locations("j"), tuple(table))
        for n in list(table)[::2]:
            table[n]["1"]["used_job_id"] = ""
        self.assertEqual(table.locations("j"), ("node_11", "node_23"))

    def test_forked_trial_indexes_match_naive_scans(self):
        rng = Random(310)
        initial = fixture()
        trials = [(IndexedCRS(copy.deepcopy(initial)), initial)]
        for step in range(200):
            indexed, plain = rng.choice(trials)
            if step % 3 == 0:
                indexed, plain = indexed.fork(), copy.deepcopy(plain)
                trials.append((indexed, plain))
            for _ in range(6):
                node = rng.choice(list(plain))
                gpu = rng.choice(list(plain[node]))
                job = rng.choice(["", "a", "b", "c", "fake_job_id_a40"])
                # IDLE with a nonempty ID is valid during the restart search.
                status = "USED" if job and rng.random() < .8 else "IDLE"
                for table in (indexed, plain):
                    table[node][gpu]["status"] = status
                    table[node][gpu]["used_job_id"] = job
            self.assertEqual(indexed, plain)
            indexed.refresh()
            free = Counter()
            for n, row in plain.items():
                expected = Counter(x["used_job_id"] for x in row.values() if x["used_job_id"])
                self.assertEqual(indexed.counts[n], expected)
                avail = sum(x["status"] == "IDLE" for x in row.values())
                self.assertEqual(indexed.free[n], avail)
                free[row["0"]["type"]] += avail
            self.assertEqual(indexed.totals, free)
            for job in ("a", "b", "c", "fake_job_id_a40", ""):
                places = tuple(n for n, row in plain.items() if any(
                    x["used_job_id"] == job for x in row.values()))
                self.assertEqual(indexed.locations(job), places)
        for indexed, plain in trials:
            self.assertEqual(indexed, plain)


if __name__ == "__main__":
    unittest.main()
