"""Check boundaries and real JPEG/GPT outputs without running a timed trial."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmark.analysis.aggregate import mean_ci
from benchmark.common.affinity import select_cpus
from benchmark.gpt.pipeline import GPTPipeline
from benchmark.query import get_data_pipeline_throughput as query
from benchmark.wide_resnet.pipeline import ImagePipeline

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "cpu_benchmark"


class TopologyAndStats(unittest.TestCase):
    def test_smt_siblings_are_separate_from_physical_scan(self):
        groups = [[i, i + 1] for i in range(0, 16, 2)]
        self.assertEqual(select_cpus(groups, 4, "physical"), [0, 2, 4, 6])
        self.assertEqual(select_cpus(groups, 12, "logical"), [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14])
        with self.assertRaises(ValueError):
            select_cpus(groups, 12, "physical")

    def test_student_t_ci_has_five_repeat_degrees_of_freedom(self):
        values = mean_ci([1, 2, 3, 4, 5])
        self.assertEqual(values["n"], 5)
        self.assertEqual(values["mean"], 3)
        self.assertAlmostEqual(values["ci95_high"], 3 + 2.776 / 2 ** .5)
        self.assertIsNone(mean_ci([None, None]))


def tiny_report():
    rows = []
    for cpu in (2, 4):
        for w in (2, 4):
            center = 100 * cpu + w
            statistic = {"mean": center, "ci95_low": center - 2, "ci95_high": center + 2, "max": center + 3}
            rows.append({"scenario": "jpeg_augment", "cpu_cores": cpu, "num_workers": w, "eligible": True,
                         "config_id": f"test-{cpu}-{w}", "run_ids": [f"test-{cpu}-{w}-r{i}" for i in range(5)],
                         "affinity_kind": "physical", "batch_size": 64, "sequence_length": None, "prefetch_factor": 2,
                         "stats": {"samples_per_second": statistic, "cpu_seconds_per_sample": {"mean": .001},
                                   "peak_memory_mb": statistic, "peak_private_commit_mb": statistic}})
    return {"configs": rows, "machine": {"physical_cores": 8, "cpu_model": "Test only"},
            "datasets": {"wide_resnet": {"dataset": "test fixture"}}, "cache_mode": "test",
            "implementation_commit": "fixture"}


class LookupContract(unittest.TestCase):
    def test_exact_and_bounded_interpolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            report = tiny_report()
            path.write_text(json.dumps(report), encoding="utf-8")
            measured = query("wide_resnet", 4, 2, 64, 2, summary_path=path)
            self.assertEqual((measured["status"], measured["measured_throughput"]), ("measured", 402))
            interpolated = query("wide_resnet", 3, 3, 64, 2, summary_path=path)
            self.assertEqual((interpolated["status"], interpolated["predicted_throughput"]), ("interpolation", 303))
            self.assertIsNone(interpolated["measured_throughput"])
            self.assertEqual(len(interpolated["provenance"]["measured_configs"]), 4)
            self.assertEqual(interpolated["memory_requirement"]["peak_sum_rss_mb"], 407)
            outside = query("wide_resnet", 6, 2, 64, 2, summary_path=path)
            self.assertEqual(outside["status"], "extrapolation")
            self.assertIsNone(outside["predicted_throughput"])
            self.assertEqual(query("wide_resnet", 4, 2, 128, 2, summary_path=path)["status"], "not_found")
            report["configs"].pop()
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(query("wide_resnet", 3, 3, 64, 2, summary_path=path)["status"], "not_found")

    def test_gpt_name_does_not_imply_scenario(self):
        with self.assertRaises(ValueError):
            query("gpt", 4, 2, 8, 2)


@unittest.skipUnless((DATA / "gpt" / "offsets.json").exists(), "Prepare pinned WikiText files to test real data")
class RealGPT(unittest.TestCase):
    def test_online_and_indexed_tokens_match_across_documents_and_wraparound(self):
        with (DATA / "gpt" / "manifest.json").open(encoding="utf-8") as stream:
            total_tokens = json.load(stream)["corpus_tokens_including_eot"]
        for seq in (512, 1024):
            with self.subTest(sequence_length=seq):
                cfg = {"sequence_length": seq, "batch_size": 8, "random_seed": 20261211}
                online = GPTPipeline({**cfg, "scenario": "gpt_online"}, DATA)
                offline = GPTPipeline({**cfg, "scenario": "gpt_preprocessed"}, DATA)
                try:
                    outputs = [np.empty((8, seq), dtype=np.int32) for _ in range(2)]
                    for batch in (0, 1, total_tokens // (8 * seq)):
                        (_, encoded), (offline_stages, offline_encoded) = (
                            pipe.batch(batch, output) for pipe, output in zip((online, offline), outputs, strict=True))
                        np.testing.assert_array_equal(*outputs)
                        self.assertGreater(encoded, 0)
                        self.assertEqual(offline_encoded, 0)
                        self.assertEqual(offline_stages["tokenization"], 0)
                finally:
                    online.close()
                    offline.close()


@unittest.skipUnless((DATA / "wide_resnet" / "imagenette2-160").exists(), "Prepare pinned Imagenette files to test real data")
class RealImages(unittest.TestCase):
    def test_jpeg_augmentation_shape_and_seeded_repeat(self):
        pipe = ImagePipeline({"random_seed": 20261211, "batch_size": 2}, DATA)
        try:
            first = np.empty((2, 3, 96, 96), dtype=np.float32)
            again = np.empty_like(first)
            stage, _ = pipe.batch(0, first)
            pipe.batch(0, again)
            self.assertGreater(stage["jpeg_decode"], 0)
            self.assertGreater(stage["normalize"], 0)
            self.assertGreater(float(first.std()), .1)
            self.assertTrue(np.isfinite(first).all())
            np.testing.assert_array_equal(first, again)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
