from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_9_simulate import HostModel
from task3_1_analysis import Run
from task3_4_history import costs, recovery, reference, summarize, trace, tracking


def fixture():
    catalog = dict(cpu_per_gpu=[3, 6], ram_gb_per_gpu=[62.5],
                   templates={"cpu_sensitive": {"fractions": [[.25], [.75]]}})
    host = HostModel(catalog, "share", 6, 62.5, "cards")
    job = dict(model_key="example", input_iter=2000, batch=8, reference_seconds=200,
               k_samples_per_s=100, template="cpu_sensitive", jct_s=1800, queue_s=300, changes=3)
    e = dict(job="j", requested=8, allocated=4, gpu="a40", round=1, restart=True)
    run = Run("sample", {}, dict(rounds=7), {"j": job}, 100)
    # Full service before admission, a queue interval, speed recovery with fewer
    # cards, subsequent card recovery with lower speed and finally both below.
    rows = []
    for i, (n, rate, changed) in enumerate(((8, 100, True), (4, 50, True), (0, 0, False),
                                            (4, 75, False), (8, 50, True), (8, 50, False),
                                            (0, 0, False))):
        active = [dict(job="j", gpu="a40", nodes=[["node", n, 0, 0]],
                       effective_samples_per_s=rate, changed=changed)] if n else []
        rows.append(dict(round=i, interval_start_s=100 + 300 * i, running=active))
    return host, job, e, run, rows


class Task34History(unittest.TestCase):
    def test_nominal_host_cap_and_requested_reference(self):
        host, job, *_ = fixture()
        self.assertEqual(reference(job, host),
                         dict(gpu_reference_sps=80., host_reference_sps=75., target_sps=75.))
        host.cpu = 3
        self.assertEqual(reference(job, host)["target_sps"], 25.)
        job["reference_seconds"] = 1600
        self.assertEqual(reference(job, host)["target_sps"], 10.)

    def test_separate_first_hits_include_wait_and_exclude_pre_admission(self):
        host, job, e, run, rows = fixture()
        event = tracking(e, job, host, 1)
        ledger = trace(run, rows, {"j": [event]})
        self.assertEqual((event["cards_recovery_s"], event["speed_recovery_s"]), (900, 600))
        self.assertEqual((event["post_run_s"], event["below_cards_s"], event["below_speed_s"]),
                         (1200, 600, 900))
        self.assertLess(event["final_speed_ratio"], 1.)
        self.assertEqual((event["post_changes"], event["post_charge_s"]), (2, 80))
        self.assertEqual(costs(job, ledger["j"]),
                         dict(jct_s=1800, queue_s=300, run_s=1500, changes=3, charge_s=120,
                              first_charge_s=40, later_charge_s=80, run_less_charge_s=1380))

    def test_same_round_never_and_overlapping_followup(self):
        host, job, e, run, rows = fixture()
        first = tracking(e, job, host, 1)
        next_event = tracking(dict(e, round=4), job, host, 2)
        trace(run, rows, {"j": [first, next_event]})
        self.assertEqual(next_event["cards_recovery_s"], 0)
        self.assertIsNone(next_event["speed_recovery_s"])
        for event in (first, next_event):
            event.update(shorter_queue_longer_jct=True, post_wait_s=0)
        stats = recovery([first, next_event])
        self.assertEqual((stats["cards_same_round"], stats["speed_never"], stats["speed_mean_s"]),
                         (1, 1, 600.))
        self.assertEqual((stats["both"], stats["cards_only"], stats["distinct_ids"]), (1, 1, 1))
        self.assertIsNone(recovery([next_event])["speed_median_s"])
        jobs = [dict(direct=True, shorter_queue_longer_jct=True, delta_jct_s=20),
                dict(direct=False, shorter_queue_longer_jct=True, delta_jct_s=30)]
        counts, totals = summarize([first, next_event], jobs)
        self.assertEqual([r["n"] for r in counts], [2, 1, 1])
        self.assertEqual([r["delta_jct_s"] for r in totals], [20, 20, 30, 50])

    def test_low_card_charge_and_delayed_first_active(self):
        host, job, e, run, rows = fixture()
        rows[0]["running"][0]["nodes"][0][1] = 1
        rows[1]["running"][0]["nodes"][0][1] = 2
        event = tracking(dict(e, round=2), job, host, 1)
        ledger = trace(run, rows, {"j": [event]})
        self.assertEqual((ledger["j"].charge_s, ledger["j"].first_charge_s), (70, 10))
        self.assertEqual((event["first_active_delay_s"], event["speed_recovery_s"]), (300, 300))

    def test_incomplete_clock_and_changes_rejected(self):
        _, job, _, run, rows = fixture()
        with self.assertRaises(ValueError):
            trace(run, rows[:-1], {})
        with self.assertRaises(ValueError):
            trace(run, rows[1:], {})
        job["changes"] = 0
        with self.assertRaises(ValueError):
            trace(run, rows, {})


if __name__ == "__main__":
    unittest.main()
