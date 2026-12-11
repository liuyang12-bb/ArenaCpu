"""Small arithmetic and diagnostic checks for the standalone Task 2.5 audit."""
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.task2_5_audit import compute_demand, descriptive, linear_slope, window_stats
from tools.task2_5_provenance import text_digest_matches


class DemandTest(unittest.TestCase):
    def test_job_demand_separates_cpu_time_and_node_scenarios(self):
        gpu = {"batch_size": 200, "iteration_time_s": 2, "valid_numeric": True, "num_hosts": 2,
               "parallel_degrees": (2, 2, 1), "throughput_samples_per_s": 100}
        profile = {"id": "test", "window": "long", "cost": descriptive([.002, .002, .002]),
                   "capacity": 300, "capacity_min": 220, "workers": 2, "cpu_cores": 4}
        [row] = compute_demand([gpu], [profile])
        self.assertAlmostEqual(row["required_core_equivalents"], .2)
        self.assertAlmostEqual(row["job_cores_rho80"], .25)
        self.assertAlmostEqual(row["node_cores_if_uniform_rho80"], .125)
        self.assertAlmostEqual(row["node_pct_single_ingest_rho80_budget8"], 3.125)
        self.assertAlmostEqual(row["node_pct_uniform_rho80_budget8"], 1.5625)
        self.assertEqual(row["feed_margin_vs_measured_loader"], 3)
        self.assertEqual(row["feed_margin_vs_slowest_trial"], 2.2)
        self.assertFalse(row["illustrative_loader_throughput_shortfall"])
        self.assertEqual(row["estimate_evidence"], "illustrative")
        self.assertIsNone(row["complete_ap_plan_id"])
        self.assertIsNone(row["actual_node_cpu_fraction"])

        [missing] = compute_demand([{**gpu, "valid_numeric": False, "throughput_samples_per_s": None}], [profile])
        self.assertIsNone(missing["estimate_evidence"])
        self.assertIsNone(missing["required_core_equivalents"])
        self.assertIsNone(missing["job_cores_rho80"])
        with self.assertRaises(ValueError):
            compute_demand([{**gpu, "throughput_samples_per_s": 400}], [profile])


class FormalWindowTest(unittest.TestCase):
    def test_formal_window_excludes_warmup_and_retains_measured_frequency(self):
        sample = lambda t: {"seconds_since_start": t, "process_tree_rss_mb": 200 + t, "private_commit_mb": None}
        raw = {"run_id": "test", "timestamp": "2026-12-11T08:00:00+00:00", "startup_seconds": 2,
               "warmup_actual_seconds": 30, "wall_time_seconds": 60, "cpu_affinity": [2],
               "memory_samples": [sample(t) for t in range(0, 61, 5)],
               "workload": "wide_resnet", "processed_samples": 2000}
        bad = {"utc": "2026-12-11T08:00:29+00:00", "ac_line": "battery"}
        good = {"utc": "2026-12-11T08:00:33+00:00", "ac_line": "ac",
                "frequency_by_cpu": [{"current_mhz": 3000, "mhz_limit": 3800}]}
        found = window_stats(raw, [bad, good], [], 1000)
        self.assertEqual(found["formal_telemetry_samples"], 1)
        self.assertEqual(found["ac_line"], ["ac"])
        self.assertEqual(found["frequency_mhz"]["median"], 3000)
        self.assertEqual(found["corpus_equivalent_passes"], 2)
        self.assertAlmostEqual(found["memory"]["process_tree_rss_mb"]["last_minus_first_mb"], 50)
        self.assertAlmostEqual(found["memory"]["process_tree_rss_mb"]["slope_mb_per_min"], 60)
        self.assertIsNone(linear_slope([(0, 1), (1, 2)]))


class CheckoutProvenanceTest(unittest.TestCase):
    def test_normal_checkout_line_endings_preserve_text_checks(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "plan.json"
            path.write_bytes(b'{\n"x": true\n}\n')
            self.assertTrue(text_digest_matches(path, sha256(b'{\r\n"x": true\r\n}\r\n').hexdigest()))
            self.assertFalse(text_digest_matches(path, sha256(b'{\r\n"x": false\r\n}\r\n').hexdigest()))


if __name__ == "__main__":
    unittest.main()
