"""Queue pressure exposure and optimistic halving ceilings on tiny synthetic rounds."""
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_3_opportunity as o


def entry(uid, *widths):
    return dict(job=uid, nodes=[[str(i), width, 6*width, 62.5*width] for i, width in enumerate(widths)])


def fixture():
    def job(seconds, queue):
        return dict(jct_s=seconds, queue_s=queue, completion_time_s=100+seconds, arrive_round=0)
    run = SimpleNamespace(jobs={"a": job(600, 0), "b": job(900, 600)}, origin=100,
                          manifest={"rounds": 1}, metrics={"rounds": 4})
    rows = [dict(round=0, interval_start_s=100, running=[entry("a", 2, 2)], pending=["b"]),
            dict(round=1, interval_start_s=400, running=[entry("a", 1)], pending=["b"]),
            dict(round=2, interval_start_s=700, running=[entry("b", 1)], pending=[]),
            dict(round=3, interval_start_s=1000, running=[], pending=[])]
    return rows, run, dict(rounds=4, slot_job_rounds=3, slot_gpu_rounds=6)


class Opportunity43(unittest.TestCase):
    def test_weighting_ceilings_and_no_donor(self):
        c = Counter()
        o.add(c, 1, [4, 1], 8)
        o.add(c, 3, [1]*8, 8)
        o.add(c, 0, [8], 8)
        info = o.summarize(c, 8)
        self.assertEqual(info["rounds"], 3)
        self.assertEqual(info["pending_rounds"], 2)
        self.assertEqual(info["waiting_job_rounds"], 4)
        self.assertAlmostEqual(info["gpu_pct"], 100*13/16)
        self.assertAlmostEqual(info["wait_weighted_gpu_pct"], 100*29/32)
        self.assertEqual(info["running_single_pct"], 75)
        self.assertEqual(info["wait_weighted_running_single_pct"], 87.5)
        self.assertEqual(info["pooled_running_single_pct"], 90.)
        self.assertEqual(info["mean_halving_cards"], 1.)
        self.assertEqual(info["wait_weighted_halving_cards"], .5)
        self.assertEqual((info["no_donor_round_pct"], info["full_no_donor_wait_pct"]), (50., 75.))
        # Coverage saturates within a snapshot, even if the aggregate offers more cards.
        self.assertEqual(info["halving_coverage_pct"], 25.)

    def test_one_receiver_per_donor_is_tighter(self):
        c = Counter()
        o.add(c, 6, [8, 2, 1], 12)
        info = o.summarize(c, 12)
        self.assertEqual(info["covered_wait"], 5)
        self.assertEqual(info["one_per_donor_wait"], 2)
        self.assertEqual(info["idle_plus_halving_wait"], 6)
        self.assertAlmostEqual(info["halving_coverage_pct"], 500/6)

    def test_strict_deficit_thresholds_weight_by_pending_count(self):
        c = Counter()
        for queue in (2, 10, 11):
            o.add(c, queue, [2], 2)
        info = o.summarize(c, 2)
        self.assertEqual((info["wait_under_half"], info["wait_under_tenth"]), (21, 11))
        self.assertAlmostEqual(info["wait_weighted_pending"], (4+100+121)/23)
        self.assertAlmostEqual(info["wait_under_half_pct"], 2100/23)
        self.assertAlmostEqual(info["wait_under_tenth_pct"], 1100/23)

    def test_empty_ratios_are_blank(self):
        c = Counter()
        o.add(c, 0, [4, 2], 8)
        info = o.summarize(c, 8)
        for name in ("gpu_pct", "running_single_pct", "no_donor_wait_pct", "halving_coverage_pct"):
            self.assertIsNone(info[name])
        o.add(c, 4, [], 8)
        info = o.summarize(c, 8)
        self.assertEqual((info["gpu_pct"], info["no_donor_wait_pct"]), (0, 100))
        self.assertIsNone(info["wait_weighted_running_single_pct"])

    def test_submission_drain_and_trailing_settlement(self):
        phases = o.ledger(*fixture(), 4)
        total = o.summarize(sum(phases.values(), Counter()), 4)
        self.assertEqual((total["rounds"], total["queue_s"]), (3, 600))
        self.assertEqual(total["halving_coverage_pct"], 50)
        sub = o.summarize(phases["submission"], 4)
        self.assertEqual((sub["halving_gpu_rounds"], sub["donor_job_rounds"]), (2, 1))
        self.assertEqual(sub["halving_coverage_pct"], 100)
        self.assertEqual(o.summarize(phases["drain"], 4)["halving_coverage_pct"], 0)

    def test_denominators_must_reconcile(self):
        rows, run, stats = fixture()
        with self.assertRaisesRegex(ValueError, "Physical exposure"):
            o.ledger(rows, run, dict(stats, slot_gpu_rounds=5), 4)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            o.ledger(rows[:-1], run, stats, 4)
        rows[0]["pending"] = ["b", "b"]
        with self.assertRaisesRegex(ValueError, "active set"):
            o.ledger(rows, run, stats, 4)
        with self.assertRaisesRegex(ValueError, "width"):
            o.add(Counter(), 2, [3], 8)
