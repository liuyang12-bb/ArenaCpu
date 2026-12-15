import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_0_memory import (CATALOG, HostModel, POLICIES, RAM, contribution, fits_low_budget,
                            paired_hosts, paired_rates, read_json, replay, summarize)


class MemoryProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = read_json(CATALOG)
        cls.job = {"job": "job_1", "template": "cpu_cache_sensitive", "k_samples_per_s": 100,
                   "requested_gpus": 2, "reference_source": "requested_official_exact"}
        cls.running = {"job": "job_1", "gpu": "a100", "nodes": [["a", 1], ["b", 1]],
                       "gpu_samples_per_s": 100, "evidence": "exact"}
        cls.nodes = {"a": ("a100", 4), "b": ("a100", 4)}

    def test_share_requires_all_input_nodes_to_reach_memory_threshold(self):
        pair = paired_hosts(self.catalog, "share")
        full = {"a": 4, "b": 1}
        partial = {"a": 3, "b": 1}
        idle = {"a": 2, "b": 1}
        self.assertFalse(fits_low_budget(self.running, self.nodes, full))
        self.assertTrue(fits_low_budget(self.running, self.nodes, partial))
        self.assertEqual(paired_rates(pair, self.job, self.running, self.nodes, idle), [100., 100.])
        for occupancy in (full, partial):
            low, high = paired_rates(pair, self.job, self.running, self.nodes, occupancy)
            self.assertAlmostEqual(low, 69.20415224913494)
            self.assertEqual(high, 100.)
            self.assertEqual(contribution(2, 100, low, high, fits=occupancy == partial)
                             ["fits_low_budget_gain_gpu_rounds"], 2 if occupancy == partial else 0)
        prop = paired_hosts(self.catalog, "prop")
        self.assertLess(paired_rates(prop, self.job, self.running, self.nodes, idle)[0], 100)

    def test_six_core_negative_control_and_fixed_cpu_match_full_share(self):
        for policy in POLICIES:
            for template in self.catalog["templates"]:
                record = {**self.job, "template": template}
                for used in (1, 2, 3, 4):
                    pinned = paired_rates(paired_hosts(self.catalog, policy), record, self.running,
                                          self.nodes, {"a": used, "b": used})
                    for cpu in (6, 12):
                        models = [HostModel(self.catalog, policy, cpu, gb, "cards") for gb in RAM]
                        rates = [m.limit(record, [(n, 1, *m.node_share(4, used, 1)) for n in self.nodes])
                                 for m in models]
                        if cpu == 6 or template != "cpu_cache_sensitive":
                            self.assertEqual(rates[0], rates[1])
                        if cpu == 12:
                            self.assertEqual(pinned, rates)

    def test_gpu_ceiling_masks_a_higher_supply_and_preserves_full_denominator(self):
        total = contribution(3, 50, 75, 100, True) + contribution(1, 100, 75, 100, False)
        summary = summarize(total)
        self.assertEqual(summary["raised_supply_gpu_rounds"], 4)
        self.assertEqual(summary["masked_by_gpu_rounds"], 3)
        self.assertEqual(summary["improved_gpu_rounds_pct"], 25)
        self.assertEqual(summary["gain_pp"], 6.25)
        self.assertEqual(summary["same_budget_upper_bound_pp"], 0)

    def test_replay_checks_window_and_keeps_paired_placements(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "jobs.json").write_text(json.dumps([self.job]), encoding="utf-8")
            with gzip.open(path / "rounds.jsonl.gz", "wt", encoding="utf-8") as stream:
                for idx in (0, 1):
                    stream.write(json.dumps({"round": idx, "running": [self.running], "pending": []}) + "\n")
            summary, jobs = replay(path, 1, 2, self.catalog, self.nodes, {})
            self.assertEqual(len(jobs), 2)
            self.assertEqual(summary["gpu_rounds"], 2)
            self.assertEqual(summary["prop"]["strict"]["improved_gpu_rounds"], 2)
            self.assertEqual(summary["share"]["strict"]["improved_gpu_rounds"], 0)
            with self.assertRaises(ValueError):
                replay(path, 1, 3, self.catalog, self.nodes, {})


if __name__ == "__main__":
    unittest.main()
