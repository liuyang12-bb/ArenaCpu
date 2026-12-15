from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_5_diagnose import cohorts, movement, leave_one_out


class DiagnosticTests(unittest.TestCase):
    def test_fixed_groups_and_additive_denominator(self):
        jobs = {str(i): dict(jct_s=i, requested_gpus=2 if i < 10 else 8, queue_s=0)
                for i in range(1, 21)}
        moved = {**jobs, "20": dict(jct_s=10, requested_gpus=8, queue_s=0)}
        group = cohorts(jobs)
        self.assertEqual(group["longest"], {"20"})
        self.assertEqual(movement(moved, jobs, group["longest"])["jct_contribution_s"], .5)
        self.assertEqual(movement(moved, jobs, group["rest"])["jct_contribution_s"], 0)
        self.assertEqual(movement(moved, jobs, group["all"])["jct_contribution_s"], .5)

    def test_every_label_removed_once(self):
        pairs = [dict(cpu="6", policy="combined", control="recover", scope="all", seed=str(s),
                      mean_jct_gain_pct=s, p95_jct_gain_pct=s, mean_queue_reduction_s=2*s,
                      mean_queue_s=10, control_mean_queue_s=10+2*s, share_slower_over_10pct=0)
                 for s in range(5)]
        result = list(leave_one_out(pairs))
        self.assertEqual([r["omitted"] for r in result], list("01234"))
        self.assertEqual([r["mean_queue_reduction_s"] for r in result], [5, 4.5, 4, 3.5, 3])
        with self.assertRaises(ValueError):
            list(leave_one_out(pairs[1:]))


if __name__ == "__main__":
    unittest.main()
