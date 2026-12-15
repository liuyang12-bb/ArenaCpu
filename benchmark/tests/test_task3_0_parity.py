import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_0_parity import compare, write_json


class Task30ParityTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = Path(tmp.name) / "a", Path(tmp.name) / "b"
        self.lines = [json.dumps(dict(round=i, pending=["a", "b"], running=[])).encode() + b"\n"
                      for i in range(3)]
        self.jobs = [dict(job=k, jct_s=900) for k in ("a", "b")]
        self.metrics = dict(rounds=3, submitted=2, completed=2)
        for i, folder in enumerate((self.a, self.b)):
            write_json(folder / "run.json", dict(seed=2901, rounds=3, observe=bool(i), fast=bool(i)))
            write_json(folder / "jobs.json", self.jobs)
            write_json(folder / "metrics.json", dict(self.metrics, schedule_total_wall_s=i, schedule_mean_wall_s=i/3))
            (folder / "rounds.jsonl.gz").write_bytes(gzip.compress(b"".join(self.lines)))

    def test_full_retains_job_order_and_only_excludes_wall_clock(self):
        report = compare(self.a, self.b)
        self.assertTrue(report["passed"])
        self.assertEqual(report["compared_rounds"], 3)
        write_json(self.b / "jobs.json", self.jobs[::-1])
        write_json(self.b / "metrics.json", dict(self.metrics, completed=1))
        report = compare(self.a, self.b)
        self.assertFalse(report["passed"])
        self.assertEqual(report["first_job_difference"]["path"], "$[0].job")
        self.assertEqual(report["first_metric_difference"]["path"], "$.completed")
        self.assertTrue(compare(self.a, self.b, 3)["passed"])

    def test_open_gzip_uses_only_written_complete_lines(self):
        encoder = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
        partial = encoder.compress(b"".join(self.lines)[:-2]) + encoder.flush(zlib.Z_SYNC_FLUSH)
        (self.b / "rounds.jsonl.gz").write_bytes(partial)
        report = compare(self.a, self.b, 3)
        self.assertTrue(report["common_lines_equal"])
        self.assertEqual(report["compared_rounds"], 2)
        self.assertFalse(report["passed"])
        self.assertTrue(compare(self.a, self.b, 2)["passed"])
        with self.assertRaises(EOFError):
            compare(self.a, self.b)

    def test_reports_first_pending_order_difference_and_incomplete_length(self):
        self.lines[1] = self.lines[1].replace(b'"a", "b"', b'"b", "a"')
        (self.b / "rounds.jsonl.gz").write_bytes(gzip.compress(b"".join(self.lines[:2])))
        report = compare(self.a, self.b)
        self.assertFalse(report["passed"])
        self.assertFalse(report["complete_logs"])
        self.assertEqual(report["different_rounds"], 1)
        self.assertEqual(report["first_round_difference"]["detail"]["path"], "$.pending[0]")

    def test_different_assignment_window_cannot_certify_prefix_equivalence(self):
        write_json(self.b / "run.json", dict(seed=2901, rounds=1440))
        report = compare(self.a, self.b, 2)
        self.assertTrue(report["common_lines_equal"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["input_difference"]["path"], "$.rounds")


if __name__ == "__main__":
    unittest.main()
