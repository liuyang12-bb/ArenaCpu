import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_0_load import audit


def run_config(rounds):
    return dict(rounds=rounds, cpu=6, ram=62.5, policy="share")


def job(name, arrival, **kwargs):
    return dict(job=name, arrive_round=arrival, template="cpu_sensitive", k_samples_per_s=8,
                requested_gpus=2, **kwargs)


def running(name, evidence="exact", cards=2, rate=5):
    return dict(job=name, gpu="a100", nodes=[["node_01", cards, 12, 125.]],
                gpu_samples_per_s=10., effective_samples_per_s=rate, evidence=evidence)


def row(i, active=(), waiting=()):
    return dict(round=i, interval_start_s=1000 + i * 300, pending=waiting, running=active)


class Task30LoadTests(unittest.TestCase):
    def test_colocation_and_fallback_are_weighted_by_physical_cards(self):
        records = [job("a", 0), job("b", 0)]
        rows = [row(0, [running("a", cards=1, rate=4),
                        running("b", "native_fallback", cards=3, rate=10)])]
        w = audit(run_config(1), records, rows)["windows"]["all"]
        self.assertEqual(w["nodes"]["colocated_node_rounds"], 1)
        self.assertEqual(w["nodes"]["gpu_rounds_on_colocated_nodes_pct"], 100)
        self.assertEqual(w["nodes"]["gpu_rounds_on_partially_filled_nodes_pct"], 0)
        self.assertEqual(w["native_fallback_pct"], 75)
        self.assertEqual(w["host"]["cpu_active_node_budget_assigned_pct"], 100)
        self.assertEqual(w["host"]["slowed_gpu_pct"], 25)
        self.assertAlmostEqual(w["host"]["gpu_weighted_loss_pp"], 15)
        self.assertAlmostEqual(w["host"]["loss_if_templates_saturate_pp"], 15)
        self.assertEqual(w["unfinished_jobs"], 2)

    def test_window_carries_accumulated_queue_and_clips_unfinished_wait(self):
        records = [job("a", 959), job("b", 960, completion_time_s=1000 + 1200 * 300, queue_s=300)]
        rows = [row(i) for i in range(959)]
        rows.append(row(959, waiting=["a"]))
        rows.append(row(960, waiting=["a", "b"]))
        rows.extend(row(i, [running("b")], ["a"]) for i in range(961, 1200))
        rows.extend(row(i, waiting=["a"]) for i in range(1200, 1440))
        out = audit(run_config(1440), records, rows)
        windows = out["windows"]
        self.assertEqual(windows["0-239"]["rounds"], 240)
        self.assertEqual(windows["240-959"]["after_last_decision"]["pending"], 1)
        self.assertEqual(windows["960-1199"]["before_first_decision"]["pending"], 1)
        self.assertEqual(windows["1200-1439"]["completions"], 1)
        self.assertEqual(windows["1200-1439"]["unfinished_jobs"], 1)
        self.assertEqual(windows["960-1439"]["queue"]["pending_job_rounds"], 481)
        self.assertEqual(windows["960-1439"]["queue"]["rounds_with_pending_and_data_slowdown"], 239)
        self.assertEqual(out["unfinished_pending_seconds"], 481 * 300)
        self.assertEqual(out["mean_observed_queue_s_all_arrivals"], 241 * 300)
        self.assertEqual(out["p95_observed_queue_s_all_arrivals"], 481 * 300)

    def test_drain_included_only_in_all(self):
        out = audit(run_config(1), [job("x", 0, completion_time_s=1600, queue_s=300)],
                    [row(0, waiting=["x"]), row(1, [running("x")]), row(2)])
        self.assertEqual(out["windows"]["0-0"]["unfinished_jobs"], 1)
        self.assertEqual(out["windows"]["all"]["unfinished_jobs"], 0)
        self.assertEqual(out["windows"]["all"]["rounds"], 3)
        self.assertIsNone(out["windows"]["0-0"]["host"]["gpu_weighted_loss_pp"])

    def test_rejects_discontinuity_disappearing_jobs_and_budget_violations(self):
        for rows in ([row(0, waiting=["x"]), row(2, waiting=["x"])],
                     [row(0, waiting=["x"]), row(1)],
                     [row(0, [running("x", cards=5)])]):
            with self.assertRaises(ValueError):
                audit(run_config(len(rows)), [job("x", 0)], rows)


if __name__ == "__main__":
    unittest.main()
