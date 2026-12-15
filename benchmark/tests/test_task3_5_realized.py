"""Exercise committed-state accounting on small in-memory episode and trial logs."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_9_simulate import HostModel
from task3_1_analysis import Run
from task3_4_episodes import follow
from task3_5_realized import Growth, collect, reconcile, summarize


def model():
    catalog = dict(cpu_per_gpu=[3, 6], ram_gb_per_gpu=[10],
                   templates={"t": {"fractions": [[.5], [1.]]}})
    return HostModel(catalog, "share", 3, 10, "cards")


def executed():
    job = dict(job="j", arrive_round=0, model_key="m", template="t", requested_gpus=2, batch=1,
               input_iter=1000, reference_seconds=250., k_samples_per_s=4., start_time_s=0,
               completion_time_s=1200, jct_s=1200, queue_s=300, changes=2)
    run = Run("fixture", dict(cpu=3, seed=3301, policy="recover", skip_rounds=2000, rounds=4),
              dict(rounds=5, gpu_rounds_by_gpu=dict(a10=4)), {"j": job}, 0)
    states = []
    for i, remaining, n, speed, changed in ((0, 1000., 1, 1, True), (1, 710., 1, 1, False),
                                             (2, 410., 0, 0, False), (3, 410., 2, 2, True),
                                             (4, 0., 0, 0, False)):
        item = dict(job="j", gpu="a10", gpu_samples_per_s=4., effective_samples_per_s=speed,
                    nodes=[["node", n, 3*n, 10*n]], remaining_iterations=remaining, changed=changed)
        states.append(dict(round=i, interval_start_s=i*300, pending=["j"] if i == 2 else [],
                           running=[item] if n else []))
    admissions = [dict(round=0, job="j", requested=2, allocated=1, gpu="a10", restart=False)]
    offer = dict(round=0, kind="offer", job="j", target_rate=2., remaining_iterations=1000.,
                 after=dict(cards=1, rate=1.), restart=False, accepted=True)
    option = dict(round=3, kind="option", job="j", target_rate=2., remaining_iterations=410.,
                  before=dict(cards=1, rate=1.), after=dict(cards=2, rate=2.), selected=True,
                  credit_s=510.)
    ledger = Growth()
    rows = follow(run, model(), states, iter(admissions), iter([offer, option]), ledger.observe)
    return run, rows, ledger


def compare_case(enabled=True, duplicate=False, changed_quota=False):
    before = dict(gpu="a10", cards=1, nodes=[["node", 1, 6, 10]], rate=2.)
    item = dict(job="j", index=1, before=before)
    trial = dict(round=3, selected=None if enabled else 1, unfiltered_pick=1, cpu=[item])
    trials = [trial] * (2 if duplicate else 1)
    state = dict(round=3, running=[
        dict(job="j", gpu="a10", nodes=[["node", 1, 3 if changed_quota else 6, 10]],
             gpu_samples_per_s=4., effective_samples_per_s=1. if changed_quota else 2.),
        dict(job="k", gpu="a10", nodes=[["node", 3, 9 if changed_quota else 6, 30]])])
    jobs = {"j": dict(requested_gpus=2, template="t", k_samples_per_s=4.)}
    counts = Counter()
    list(reconcile([state], iter(trials), enabled, model(), jobs, {"node": ("a10", 4)}, counts))
    return counts


class RealizedTests(unittest.TestCase):
    def test_committed_growth_resume_credit_and_gpu_hours(self):
        row, delays = collect(*executed(), Counter())
        self.assertEqual((row["grows"], row["cards_added"], row["resume_grows"]), (1, 1, 1))
        self.assertEqual((row["credit_checks"], row["event_work_checks"]), (1, 2))
        self.assertEqual((row["gpu_rounds"], row["active_job_rounds"], row["gpu_hours"]), (4, 3, 1/3))
        self.assertEqual(row["speed_recovery_pct"], 100.)
        self.assertEqual(delays, {"speed": [900], "cards": [900]})
        self.assertEqual(row["speed_recovered_on_growth"], 1)

    def test_partial_episodes_or_incorrect_gpu_ledger_rejected(self):
        run, rows, g = executed()
        run.metrics["gpu_rounds_by_gpu"]["a10"] += 1
        with self.assertRaisesRegex(ValueError, "allocation counts"):
            collect(run, rows, g, Counter())
        with self.assertRaisesRegex(ValueError, "unmatched"):
            collect(run, [], g, Counter())

    def test_growth_without_speedup(self):
        g = Growth()
        first, second = dict(cards=1, rate=2.), dict(cards=3, rate=1.)
        g.observe(dict(job="j", kind="active", actions=["start"], round=2, before=None, after=first))
        g.observe(dict(job="j", kind="active", actions=["grow"], round=4, before=first, after=second))
        g.observe(dict(job="j", kind="complete", round=6, before=second))
        self.assertEqual(g.stats["cards_added"], 2)
        self.assertEqual(g.stats["growth_no_gain"], 1)
        self.assertEqual(g.stats["growth_slower"], 1)
        self.assertEqual(g.stats["gpu_rounds"], 8)

    def test_filter_counts_by_last_proposal_not_by_attempt(self):
        stats = compare_case(duplicate=True)
        self.assertEqual(stats["filtered"], 2)
        self.assertEqual(stats["cpu_changes"], 2)
        for prefix in ("filtered_", "changed_"):
            self.assertEqual(stats[prefix + "job_rounds"], 1)
            self.assertEqual(stats[prefix + "contract_kept"], 1)
            self.assertEqual(stats[prefix + "cpu_lift"], 1)

    def test_unchanged_layout_alone_does_not_confirm_cpu_lift(self):
        stats = compare_case(changed_quota=True)
        self.assertEqual(stats["filtered_layout_kept"], 1)
        self.assertEqual(stats["filtered_contract_kept"], 0)
        self.assertEqual(stats["filtered_cpu_lift"], 0)
        dry = compare_case(enabled=False)
        self.assertEqual(dry["cpu_dominated"], 1)
        self.assertEqual(dry["filtered"], 0)

    def test_aggregate_counts_and_paired_difference(self):
        r, intervals = collect(*executed(), Counter())
        other = dict(r, policy="cpu_first", grows=0, cards_added=0)
        summary = {x["policy"]: x for x in summarize([(r, intervals), (other, intervals)])}
        self.assertEqual(summary["recover"]["mean_grows_saved_vs_recover"], 0.)
        self.assertEqual(summary["cpu_first"]["mean_grows_saved_vs_recover"], 1.)
        self.assertEqual(summary["cpu_first"]["speed_median_s"], 900.)


if __name__ == "__main__":
    unittest.main()
