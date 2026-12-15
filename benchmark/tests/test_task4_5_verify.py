import json
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task4_5_verify as v


class MultiqueueVerification(TestCase):
    def test_clock_and_interruption(self):
        r = dict(job="j", arrive_round=3, completion_time_s=3000, start_time_s=1500,
                 jct_s=1800, queue_s=600, debt_s=0, remaining_iterations=0)
        self.assertEqual(v.clocks(r), (1800, 600, 300))
        for invalid in (dict(debt_s=1), dict(queue_s=0), dict(jct_s=1500), dict(remaining_iterations=1)):
            with self.assertRaises(ValueError):
                v.clocks(r | invalid)

    def test_tiers_follow_original_alias_and_window(self):
        labels = {(1, "a"): 1, (2, "a"): 2, (2, "b"): 3, (1, "b"): 2}
        rows = {(1, "b"): (600, 300, 0), (2, "b"): (900, 600, 300),
                (1, "a"): (300, 0, 0), (2, "a"): (1200, 300, 300)}
        out = v.tiers(rows, labels)
        self.assertEqual([out[i]["jobs"] for i in v.LEVELS], [1, 2, 1])
        self.assertEqual(out[2]["mean_jct_s"], 900)
        self.assertEqual(out[2]["p95_jct_s"], 1200)
        self.assertEqual(out[2]["mean_queue_s"], 300)
        self.assertEqual(out[2]["mean_resume_wait_s"], 150)
        with self.assertRaises(ValueError):
            v.tiers(rows, labels | {(3, "a"): 1})

    def test_fast_and_slow_must_preserve_balanced_labels(self):
        levels = [i for i, count in enumerate(v.SCENARIOS["balanced"], 1) for _ in range(count)]
        labels = dict(zip(sorted(v.ALIASES), levels))
        with patch.object(Path, "read_bytes", return_value=json.dumps(labels).encode()):
            self.assertEqual(v.labels_for(Path(), "fast", 4601, labels), labels)
            changed = labels | {"job_001": 3, "job_320": 1}
            with self.assertRaises(ValueError):
                v.labels_for(Path(), "slow", 4601, changed)
            with self.assertRaises(ValueError):
                v.labels_for(Path(), "ordinary", 4601, None)

    def test_pairing_not_completion_order(self):
        a = {"a": (300, 0, 0), "b": (1200, 600, 300)}
        b = {"b": (900, 300, 300), "a": (900, 300, 0)}
        row = dict(jobs=2, mean_jct_s=750, p95_jct_s=1200, mean_queue_s=300,
                   mean_jct_gain_pct=100/6, faster=1, slower=1, queue_worse=1)
        v.point(row, a, b)
        with self.assertRaises(ValueError):
            v.point(row | {"faster": 2}, a, b)
        with self.assertRaises(ValueError):
            v.point(row, a, {"a": b["a"]})

    def test_paired_interval_and_zero_denominator(self):
        x = {k: ([0]*5000 if "queue" in k else [300]*5000) for k in v.TIMES}
        y = {k: [2*z for z in values] for k, values in x.items()}
        row = dict(lo95=50, hi95=50, mean_queue_gain_pct_lo95="", p95_jct_saved_s_hi95=300)
        v.bootstrap(row, x, y)
        with self.assertRaises(ValueError):
            v.bootstrap(row | {"hi95": 51}, x, y)
