import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import read_json
from task2_9_profiles import CATALOG
from task3_0_candidates import Rates, compare, trial_scores, tuning_seconds, P


def sample():
    rates = Rates.__new__(Rates)
    rates.cfg = dict(cpu=3, ram=62.5)
    rates.nodes = {"x": ("a100", 4), "y": ("v100", 16)}
    rates.catalog = read_json(CATALOG)
    rates.jobs = {j: dict(batch=1, k_samples_per_s=110., model_key="test", requested_gpus=4,
                          template="cpu_sensitive", reference_source="requested_official_exact")
                  for j in ("a", "b")}
    rates.gpu = {"test": {"1_a100_1_n_4_d": [120., True], "1_v100_1_n_4_d": [80., True],
                          "1_v100_1_n_8_d": [220., True]}}
    return rates


def options(neighbour=False):
    cells = ["b"] * 8 + [""] * 8 if neighbour else [""] * 16
    return dict(seq=1, base={"x": ["a"] * 4, "y": cells}, selected=None,
                candidates=[dict(job="a", feasible=True, move="htc", to="v100", cards=4,
                                 rows={"x": [""] * 4, "y": cells[:8] + ["a"] * 4 + [""] * 4})])


def score(rates, event, excluded, work=1e9):
    return list(trial_scores(rates, event, {"a": frozenset(("x", i) for i in range(4)),
                 "b": frozenset(("y", i) for i in range(8))}, {"a": work, "b": 1e8}, excluded))


class Task30Candidates(unittest.TestCase):
    def test_cost_uses_physical_slots(self):
        before = {("n", 0), ("n", 1)}
        self.assertEqual(tuning_seconds({("n", 0)}, before), 0)
        self.assertEqual(tuning_seconds({("n", 2), ("n", 1)}, before), 20)
        self.assertEqual(tuning_seconds({("n", k) for k in range(8)}, before), 40)
        with self.assertRaises(ValueError):
            tuning_seconds(before, None)

    def test_same_card_reversal_requires_extra_supply(self):
        x, = score(sample(), options(), [])
        self.assertLess(x["post"][0], x["pre"][0])
        self.assertEqual(x["post"][1], x["pre"][1])
        self.assertGreater(x["post"][P], x["pre"][P])
        self.assertLess(x["net"][1], 0)
        self.assertGreater(x["net"][P], 0)
        self.assertTrue(x["strict"])
        self.assertEqual(x["after_cost"], 40)
        _, _, winners, _ = compare([x], None)
        self.assertEqual(winners[0]["move"], "stay")
        self.assertEqual(winners[P]["move"], "htc")

    def test_affected_peers_can_reverse_the_gain(self):
        x, = score(sample(), options(True), [])
        self.assertEqual(x["affected"], 2)
        self.assertGreater(x["target_gain"], 0)
        self.assertGreater(x["bystander_loss"], x["target_gain"])
        self.assertLess(x["net"][P], 0)

    def test_progress_stops_at_completion(self):
        x, = score(sample(), options(), [], work=2.)
        self.assertEqual(x["net"], [0.] * 6)
        self.assertEqual(compare([x], None)[2][P]["move"], "stay")

    def test_missing_or_fallback_does_not_count_as_strict(self):
        rates = sample()
        rates.gpu["test"]["1_v100_1_n_4_d"][1] = False
        x, = score(rates, options(), [])
        self.assertFalse(x["strict"])
        other = sample()
        del other.gpu["test"]["1_v100_1_n_4_d"]
        skipped = []
        self.assertEqual(score(other, options(), skipped), [])
        self.assertEqual(skipped, [[0, "after", "a", "test", "1_v100_1_n_4_d"]])
