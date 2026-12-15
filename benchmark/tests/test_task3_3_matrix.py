import sys
from pathlib import Path
import unittest
from collections import Counter
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_3_inputs import ids, overlap
from task3_3_matrix import BASE, ROOT, SEEDS, POLICIES, TRACES, matrix, dirname
from task3_3_run import COUNTS, options, verify_frozen


class HeldOutTests(unittest.TestCase):
    def test_balanced_matrix_without_selection(self):
        cells = list(matrix())
        self.assertEqual(len(cells), 120)
        self.assertEqual(len({dirname(c) for c in cells}), len(cells))
        self.assertEqual(set(cells), set(product(TRACES, (3, 6), SEEDS, POLICIES)))
        self.assertEqual(set(SEEDS), set(range(3301, 3306)))
        self.assertEqual(sum(COUNTS.values()), 1515)
        self.assertEqual(Counter(c.policy for c in cells), {p: 30 for p in POLICIES})

    def test_disjoint_source_ids_not_per_trace_aliases(self):
        x = ids({"job_001": (1, {"job_id": "orig1"})})
        y = ids({"job_001": (20, {"job_id": "orig2"})})
        self.assertEqual(overlap({"a": x, "b": y}), {"a/b": 0})
        z = ids({"job_008": (0, {"job_id": "orig1"})})
        with self.assertRaises(ValueError):
            overlap({"a": x, "c": z})
        with self.assertRaises(ValueError):
            ids({"a": (0, {"job_id": "orig1"}), "b": (0, {"job_id": "orig1"})})

    def test_trace_and_budget_options(self):
        for trace, (filename, skip, n) in TRACES.items():
            for policy in POLICIES:
                a = options(trace, 6, 3302, policy, ROOT, BASE)
                self.assertEqual((a.trace_type, a.trace_filename, a.skip_rounds, a.rounds), (trace, filename, skip, n))
                self.assertEqual((a.cpu, a.ram, a.percent, a.supply, a.seed), (6, 62.5, 50, 1.1, 3302))
                self.assertEqual(a.policy, policy)
                self.assertEqual(hasattr(a, "retry_sha256"), policy in ("retry_only", "joint_retry"))
        self.assertEqual(TRACES["philly"][1:], (2000, 3716))
        self.assertEqual(TRACES["helios"][0], "simulate_trace_venus.csv")
        self.assertEqual(TRACES["pai"][0], "simulate_trace_pai.csv")

    def test_modified_config_forbidden(self):
        a = options("philly", 3, 3301, "joint_retry", ROOT, BASE)
        verify_frozen(a)
        a.supply = 1.25
        with self.assertRaisesRegex(ValueError, "supply"):
            verify_frozen(a)


if __name__ == "__main__":
    unittest.main()
