from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_4_controls import sensitivity
from task3_4_effects import account, calibration, fixed_groups, partition


def job(job_id, retry, veto, queue, run, speed=""):
    return dict(cpu="6", seed="1", job=job_id, admissions=str(retry), vetoes=str(veto),
                charge_s="10", jct_s=str(queue + run), queue_s=str(queue), run_s=str(run),
                speed_recovery_s=speed)


class EffectsTests(unittest.TestCase):
    def setUp(self):
        self.x = {("1", "a"): job("a", 0, 1, 300, 300), ("1", "b"): job("b", 0, 0, 0, 1200)}
        self.y = {("1", "a"): job("a", 1, 0, 0, 900, "0"), ("1", "b"): job("b", 0, 0, 0, 600)}

    def test_partition_reconciles(self):
        rows = []
        account({}, self.x, self.y, rows)
        self.assertEqual(rows[0]["contribution_jct_s"], -150)
        self.assertEqual(sum(r["contribution_jct_s"] for r in rows[1:]), -150)
        self.assertEqual(rows[1]["more_wait_sooner"], 1)
        self.assertEqual(rows[3]["slower"], 1)
        self.assertEqual(partition(job("a", 1, 1, 300, 300), self.y["1", "a"]), "veto")

    def test_control_membership_frozen(self):
        by = {("6", p): self.x if p != "joint_retry" else self.y
              for p in ("joint_retry", "recover", "combined", "admit")}
        rows = list(fixed_groups("6", by))
        direct = [r for r in rows if r["cohort"] == "control_retry"]
        self.assertEqual([r["observations"] for r in direct], [1, 1, 1, 1])
        self.assertEqual([r["admissions"] for r in direct], [1, 0, 0, 0])
        self.assertEqual(direct[0]["reached_after_admission"], 1)
        self.assertEqual(direct[1]["mean_saved_jct_s"], 300)
        self.assertEqual(direct[1]["contribution_jct_s"], 150)

    def test_observed_delays_only(self):
        r = dict(cpu="6", policy="recover", first_offer_wait_s="300", first_offer_accepted="True",
                 first_offer_shrink_finish_s="800", first_offer_restore_s="600", first_offer_round="2",
                 completion_round="5", speed_recovery_s="")
        result, = calibration([r, dict(r, speed_recovery_s="900")])
        self.assertEqual(result["observations"], 2)
        self.assertEqual(result["started_or_recovered"], 1)
        self.assertEqual(result["recovered_by_estimate"], 0)
        self.assertEqual(result["mean_finish_error_s"], -100)

    def test_primary_includes_guarded_runs(self):
        r = dict(cpu="6", scope="all", seed="1", policy="recover", control="joint_retry",
                 guarded="True", extra=False, mean_jct_gain_pct=3, p95_jct_gain_pct=0, mean_queue_reduction_s=1)
        rows = sensitivity([r, dict(r, seed="2", guarded="False", extra=True, mean_jct_gain_pct=-1)])
        self.assertEqual([x["pairs"] for x in rows], [2, 1, 1, 0])
        self.assertEqual([x["mean_jct_gain_pct"] for x in rows], [1, -1, 3, None])


if __name__ == "__main__":
    unittest.main()
