from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task4_4_verify as v


class IndependentVerifier(TestCase):
    def test_pooled_nearest_rank_and_duplicate_windows(self):
        blocks = [[(i, 0) for i in range(1, 11)], [(i, i-1) for i in range(11, 21)]]
        values = v.series(blocks, [[0, 1], [1], [0, 0]])
        self.assertEqual(values["p95_jct"], [19, 20, 10])
        self.assertEqual(values["p95_queue"], [18, 19, 0])
        self.assertEqual(values["mean_jct"], [10.5, 15.5, 5.5])
        self.assertEqual(values["mean_queue"], [7.25, 14.5, 0])

    def test_interactions_and_negative_contribution(self):
        means = {p: 200 - 10*("resource" in s) + 4*("restart" in s)
                 - 6*({"resource", "arrival"} <= s) for s, p in v.CUBE.items()}
        results = v.shapley(means)
        self.assertEqual(results["resource"], dict(saved_s=13, contribution_pp=6.5))
        self.assertEqual(results["arrival"], dict(saved_s=3, contribution_pp=1.5))
        self.assertEqual(results["restart"], dict(saved_s=-4, contribution_pp=-2.0))

    def test_interval_order_statistics_and_mismatch(self):
        self.assertEqual(v.ci(list(reversed(range(5000)))), (124, 4874))
        self.assertEqual(v.ci([None]*5000), (None, None))
        with self.assertRaises(ValueError):
            v.check({"lo95": "12.345"}, "lo95", 12.344)

    def test_full_cube_has_twelve_single_switch_contrasts(self):
        self.assertEqual(len({(v.CUBE[s], v.CUBE[s-{f}]) for s in v.CUBE for f in s}), 12)
