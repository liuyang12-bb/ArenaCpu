"""Task 3.9 wait reconciliation and distinct relative and absolute worst cases."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_1_analysis import INPUTS, Run
from task3_9_wait import compare, recover


def fixture():
    job = dict(arrive_round=1, completion_time_s=1600, start_time_s=700, jct_s=1200, queue_s=600)
    run = Run("test", {}, {"rounds": 6}, {"j": job}, 100)
    rows = [dict(round=i, interval_start_s=100+300*i, pending=["j"] if i in (1, 3) else [],
                 running=[{"job": "j"}] if i in (2, 4) else []) for i in range(6)]
    return run, rows


class WaitTest(unittest.TestCase):
    def test_initial_and_interrupted(self):
        job = recover(*fixture())["j"]
        self.assertEqual((job["initial_wait_s"], job["resume_wait_s"], job["run_s"]), (300, 300, 600))

    def test_bad_history(self):
        run, rows = fixture()
        rows[2]["pending"].append("j")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            recover(run, rows)
        run, rows = fixture()
        run.jobs["j"]["queue_s"] = 300
        with self.assertRaisesRegex(ValueError, "waiting"):
            recover(run, rows)
        run, rows = fixture()
        run.jobs["j"]["start_time_s"] += 300
        with self.assertRaisesRegex(ValueError, "first start"):
            recover(run, rows)

    def test_distinct_cases_and_repeated_aliases(self):
        def table(seconds):
            return {(i, "j"): dict(dict.fromkeys(INPUTS, 1), initial_wait_s=0, resume_wait_s=0,
                                    run_s=t, queue_s=0, jct_s=t) for i, t in enumerate(seconds)}

        a, b = table([900, 4200, 600, 900]), table([300, 3000, 1200, 900])
        a[0, "j"].update(initial_wait_s=300, queue_s=300, run_s=600)
        result = compare(a, b)
        self.assertEqual((result["faster"], result["equal"], result["slower"]), (1, 1, 2))
        self.assertEqual(result["worst_ratio"]["jct_ratio"], 3)
        self.assertEqual(result["worst_ratio"]["delta"]["queue_s"], 300)
        self.assertEqual(result["worst_ratio"]["delta"]["run_s"], 300)
        self.assertEqual(result["worst_delta"]["seed"], 1)
        self.assertEqual(result["worst_delta"]["delta"]["jct_s"], 1200)
        self.assertEqual(result["levels"]["mean_initial_wait_s"], 75)
        self.assertEqual(result["levels"]["p95_initial_wait_s"], 300)


if __name__ == "__main__":
    unittest.main()
