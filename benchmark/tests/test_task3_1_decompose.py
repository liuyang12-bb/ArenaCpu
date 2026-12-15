from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_1_analysis import INPUTS, SCENARIO, SOURCES, Run
from task3_1_decompose import decompose, rows


def run(policy, durations):
    m = dict.fromkeys(SCENARIO + SOURCES, "fixture")
    m.update(rounds=4, seed=2901, policy=policy, execution_policy="share", swap_exceptions=0)
    origin = 12345
    jobs = {}
    for i, jct in enumerate(durations):
        row = dict.fromkeys(INPUTS, "fixture")
        row.update(arrive_round=i % 2, reference_seconds=i + 1, jct_s=jct,
                   completion_time_s=origin + (i % 2) * 300 + jct)
        jobs[f"j{i}"] = row
    return Run(policy, m, {}, jobs, origin)


class Task31Decompose(unittest.TestCase):
    def test_shared_clock_with_late_arrival_and_boundary_completion(self):
        share, rank = run("share", [1500, 600]), run("host_rank", [1200, 1800])
        row, = list(rows([rank, share]))
        self.assertEqual((row["completed_by_cutoff"], row["control_completed_by_cutoff"]), (1, 1))
        self.assertEqual(row["cutoff_s"], 12345 + 1200)
        self.assertEqual(row["submission_reduction_s"], -150)
        self.assertEqual(row["drain_reduction_s"], -300)
        self.assertEqual(row["mean_jct_reduction_s"], -450)
        self.assertEqual(row["p50_jct_reduction_s"], -600)
        self.assertEqual((row["trimmed_out_jobs"], row["trimmed_mean_jct_reduction_s"]), ("j1", 300))
        self.assertEqual((row["largest_benefit_job"], row["largest_harm_job"]), ("j0", "j1"))

    def test_trim_by_input_duration_and_absolute_loss_concentration(self):
        share = run("share", [3000] * 101)
        test = run("host_aware", [3000 + 300 * i for i in range(1, 7)] + [3000] * 95)
        row = decompose(test, share)
        self.assertEqual(row["trimmed_out_jobs"], "j100|j99")
        self.assertAlmostEqual(row["trimmed_mean_jct_reduction_s"], -6300 / 99)
        self.assertEqual(row["largest_harm_job"], "j5")
        self.assertIsNone(row["largest_benefit_job"])
        self.assertAlmostEqual(row["top5_harm_pct"], 100 * 20 / 21)

    def test_no_harm_has_no_percentage(self):
        row = decompose(run("idle", [300]), run("share", [300]))
        self.assertIsNone(row["top5_harm_pct"])
        self.assertIsNone(row["largest_harm_job"])
        self.assertIsNone(row["trimmed_mean_jct_gain_pct"])

    def test_reject_different_inputs_or_missing_control(self):
        test = run("gpu_norm", [300])
        test.jobs["j0"]["reference_seconds"] += 1
        with self.assertRaises(ValueError):
            list(rows([test, run("share", [300])]))
        with self.assertRaises(ValueError):
            list(rows([test]))


if __name__ == "__main__":
    unittest.main()
