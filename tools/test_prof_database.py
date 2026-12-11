"""Regression tests for the verified artifact's schema and exact lookups."""

import unittest
from unittest.mock import patch

from inspect_prof_database import ESTIMATE_SOURCE, OPTIMAL_SOURCE, PRIMARY, estimate_records, load_official, primary_records
from query_prof_database import query_performance


class ProfileDatabaseTests(unittest.TestCase):
    def test_pinned_files_and_lineage(self):
        data, meta = load_official(PRIMARY)
        self.assertEqual(meta["pickle_protocol"], 4)
        self.assertEqual(data["optimal"], load_official(OPTIMAL_SOURCE)[0])
        self.assertEqual(len(primary_records(data)), 329)
        estimates, sentinels = estimate_records(load_official(ESTIMATE_SOURCE)[0])
        self.assertEqual(len(estimates), 2228)
        self.assertEqual(sum(s["sentinel_count"] for s in sentinels), 120)

    def test_changed_bytes_refused(self):
        with patch("inspect_prof_database.Path.read_bytes", return_value=b"untrusted file"):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_official(PRIMARY)

    def test_optimal_has_no_ap_identity_and_preserves_layout(self):
        result = query_performance("wide_resnet_1B_256", "a100", 4, "optimal")
        self.assertEqual(result["status"], "found")
        self.assertEqual({r["device_key"] for r in result["records"]}, {"1_a100_1_n_4_d", "2_a100_2_n_2_d"})
        for r in result["records"]:
            self.assertIsNone(r["parallel_degrees"])
            self.assertEqual(r["throughput_samples_per_s"], 256 / r["iteration_time_s"])

    def test_estimates_keep_duplicates_and_source(self):
        result = query_performance("moe_2.4B_512", "a100", 2, (1, 2, 1), device_key="1_a100_1_n_2_d")
        self.assertEqual(result["source"], "arena_estimate")
        self.assertEqual([r["list_index"] for r in result["records"]], [1, 3])
        self.assertNotEqual(result["records"][0]["iteration_time_s"], result["records"][1]["iteration_time_s"])

    def test_missing_model_layout_and_ap_do_not_fall_back(self):
        self.assertEqual(query_performance("gpt_1.3B_256", "a40", 4, "optimal")["status"], "not_found")
        self.assertEqual(query_performance("wide_resnet_1B_256", "a40", 4, "optimal",
                                           device_key="1_a40_1_n_4_d")["status"], "not_found")
        self.assertEqual(query_performance("wide_resnet_1B_256", "v100", 4, (1, 4, 1))["status"], "not_found")

    def test_unavailable_no_throughput(self):
        primary = query_performance("moe_10B_1024", "a100", 4, "optimal", device_key="2_a100_2_n_2_d")
        secondary = query_performance("bert_1.3B_128", "a40", 1, (1, 1, 1))
        for result in (primary, secondary):
            self.assertEqual(result["status"], "unavailable")
            self.assertTrue(all(r["throughput_samples_per_s"] is None for r in result["records"]))


if __name__ == "__main__":
    unittest.main()
