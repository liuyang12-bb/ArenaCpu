from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_5_policy import (CPU_FIRST, PREVIEW, PROTECT, choose, dominated, factor, layout, p95,
                            same_contract)
from task3_5_telemetry import TOTALS, check_timing, summarize


class HostPriorityTests(unittest.TestCase):
    def test_ablations(self):
        self.assertEqual(set(PREVIEW) & set(CPU_FIRST) & set(PROTECT), {"combined", "fixed_ram"})
        self.assertEqual([x[0] for x in (PREVIEW, PROTECT, CPU_FIRST)], ["preview", "protect", "cpu_first"])
        self.assertNotIn("reference", PREVIEW + PROTECT + CPU_FIRST)

    def test_protect_pending_peers_and_tail(self):
        self.assertEqual(factor(1, 0, 200, 100), 0)
        self.assertEqual(factor(0, 1, 200, 100), 0)
        self.assertEqual(factor(0, 0, 200, 100), 1)
        self.assertEqual(factor(0, 0, 50, 100), .5)

    def test_cpu_substitution(self):
        current, more = dict(cards=2, rate=100), dict(cards=4)
        self.assertTrue(dominated(current, more, 90, 90, 0, -1))
        self.assertFalse(dominated(current, more, 90, 100, 0, -1))
        self.assertFalse(dominated(current, more, 100, 90, 0, -1))
        self.assertFalse(dominated(current, more, 80, 80, 1, -1))
        self.assertFalse(dominated(current, more, 80, 80, -1, 1))
        self.assertFalse(dominated(current, dict(cards=2), 80, 80, -1, -1))

    def test_exclusion_preserves_tie_break_and_can_abstain(self):
        plans = [["a", 3], ["b", 4], ["c", 5]]
        self.assertEqual(choose([10, 10, 10], plans), 2)
        self.assertEqual(choose([10, 10, 10], plans, {2}), 1)
        self.assertEqual(choose([-5, None, -3], plans, {2}), 0)
        self.assertIsNone(choose([None, 0, 5], plans, {1, 2}))

    def test_stable_layout_is_not_stable_quota(self):
        a = dict(gpu="g", nodes=[("n1", 1, 3, 62.5), ("n2", 1, 3, 62.5)])
        b = dict(gpu="g", nodes=[("n2", 1, 5, 62.5), ("n1", 1, 3, 62.5)])
        self.assertEqual(layout(a), layout(b))
        self.assertFalse(same_contract(a, b))
        self.assertTrue(same_contract(a, dict(gpu="g", nodes=a["nodes"][::-1])))

    def test_round_timing(self):
        self.assertEqual(p95(list(range(1,21))), 19)
        samples = [dict(round=0, schedule_s=1, decision=False),
                   dict(round=1, schedule_s=2, decision=True)]
        timing = dict(rounds=2, decisions=1, p95_s=2, decision_p95_s=2)
        for k in TOTALS:
            timing[k] = timing[k+"_p95"] = 0
        check_timing(samples, timing, 3)
        with self.assertRaises(ValueError):
            check_timing(samples, timing, 4)


if __name__ == "__main__":
    unittest.main()
