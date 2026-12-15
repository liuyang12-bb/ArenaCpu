"""Regression checks for the input clock and the JCT accounting identity."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_6_matrix as matrix
from task3_6_diagnostics import components


class TestSmallJobs(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(matrix.CELLS), 192)
        self.assertEqual(len({matrix.inputs(Path("."), c) for c in matrix.CELLS}), 24)
        self.assertEqual(len({matrix.folder(Path("."), c) for c in matrix.CELLS}), 192)

    def test_ceil_and_relative_deadlines(self):
        original = dict(num_iteration="159", submission_time="12", deadline="105.75")
        stamps = [25, 25, 26, 32]
        result = list(matrix.transform([original]*4, stamps, 2))
        self.assertEqual([int(r["submission_time"]) for r in result], [25, 25, 111, 625])
        self.assertEqual(result[2]["deadline"], "204.75")
        self.assertEqual(result[0]["num_iteration"], "19")
        self.assertEqual(original["num_iteration"], "159")

    def test_bad_load(self):
        for stamps, work in (([3, 3], 40), ([3, 2, 5], 40), ([1, 2], 39)):
            row = dict(num_iteration=str(work), submission_time="1", deadline="10")
            with self.assertRaises(ValueError):
                list(matrix.transform([row]*len(stamps), stamps, 2))

    def test_cost_does_not_invent_rates(self):
        row = dict(model_name="moe__690M", batch_size="256", gpu_type="a40",
                   num_gpu="4", num_iteration="159")
        oracle = {"moe_690M_256": {"2_a40_2_n_2_d": (512, False)}}
        self.assertEqual(matrix.request(row, {"a40": 2}, oracle), (6000, False))
        with self.assertRaises(KeyError):
            matrix.request(row, {"a40": 2}, {})

    def test_wait_is_not_double_counted(self):
        def job(jct, queue, first):
            return dict(jct_s=jct, queue_s=queue, start_time_s=first, completion_time_s=jct)
        result = components([(job(70, 10, 0), job(100, 25, 20)), (job(110, 0, 0), job(100, 5, 5))])
        self.assertEqual(result["initial_pp"], 12.5)
        self.assertEqual(result["resume_pp"], -2.5)
        self.assertEqual(result["active_pp"], 0)
        self.assertEqual(result["jct_pp"], 10)
        self.assertEqual(result["control_wait_share_pct"], 15)
        self.assertEqual(result["slower_over_10pct"], 0)
        self.assertEqual(result["less_wait_but_slower"], 1)


if __name__ == "__main__":
    unittest.main()
