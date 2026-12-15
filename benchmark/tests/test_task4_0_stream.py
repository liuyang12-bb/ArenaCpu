"""Task 4.0 stream input pairing, clock and process isolation."""
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task4_0_stream as s


def jobs(count=320):
    # The second source deliberately restarts its clock. New timestamps
    # must depend only on rank and combined work, preserving deadline offsets.
    return [dict(job_id=str(j), submission_time=str(1000 + (j % 160)**2),
                 deadline=str(Decimal(1200 + (j % 160)**2)+Decimal(".25")),
                 num_iteration=str((j+1)*5), num_gpu="1", model_name="tiny")
            for j in range(count)]


class Stream(unittest.TestCase):
    def test_pairwise_source_only_and_legacy_paths(self):
        self.assertEqual(s.PAIRS, {4101: (4001,4002), 4102: (4003,4004),
                                   4103: (4005,4006), 4104: (4007,4008)})
        self.assertEqual(s.CELLS, tuple((30,3,6,False,i,"share") for i in range(4101,4105)))
        self.assertEqual(s.inputs(s.BASE,s.CELLS[0]).name, "m30_l3_s4101")
        self.assertEqual(s.folder(s.BASE,s.CELLS[-1]).name, "m30_l3_c6_free_s4104_share")
        self.assertEqual(s.END-s.OFFSET, s.JOBS*len(s.SEEDS))

    def test_single_ceil_for_the_entire_stream_and_no_midpoint_reset(self):
        rows = jobs()
        cost = 3*128*300000*38+1
        result, length = s.uniform(rows, cost)
        self.assertEqual(length, 39)
        self.assertEqual(rows, jobs())
        self.assertEqual([x["job_id"] for x in result], [str(i) for i in range(320)])
        self.assertEqual((result[0]["submission_time"], result[-1]["submission_time"]), ("1000", "12700"))
        self.assertLess(int(result[159]["submission_time"]), int(result[160]["submission_time"]))
        for src, dst in zip(rows, result, strict=True):
            self.assertEqual(Decimal(dst["deadline"])-int(dst["submission_time"]), Decimal("200.25"))
            self.assertEqual(dict(dst, deadline=src["deadline"], submission_time=src["submission_time"]), src)
        bins = s.arrivals(result, length)
        self.assertEqual((min(bins), max(bins), sum(bins)), (8,9,320))
        _, expected = s.audit37.primary.window(result,0,length)
        self.assertEqual([sum(r == t for r,_ in expected.values()) for t in range(length)], bins)

    def test_all_allowed_lengths_have_balanced_arrivals_and_inclusive_end(self):
        for length in (1, 2, 3, 39, 48, 57, 160, 319):
            result, n = s.uniform(jobs(), 3*128*300000*length)
            self.assertEqual(n, length)
            bins = s.arrivals(result, n)
            self.assertEqual(sum(bins), 320)
            self.assertLessEqual(max(bins)-min(bins), 1)
            self.assertGreater(min(bins), 0)
        self.assertEqual(s.arrivals([{"submission_time": t} for t in (0,300,301,600)],2), [2,2])

    def test_invalid_work_duplicate_source_or_empty_intervals(self):
        with self.assertRaises(ValueError):
            s.uniform(jobs(), 0)
        with self.assertRaises(ValueError):
            s.uniform(jobs(2), 3*s.ROUND_MS+1)
        rows = jobs()
        rows[160]["job_id"] = rows[0]["job_id"]
        with self.assertRaises(ValueError):
            s.uniform(rows, 3*s.ROUND_MS)
        with self.assertRaises(ValueError):
            s.arrivals([dict(submission_time=x) for x in (0,100,900)],3)

    def test_raw_reuse_is_rejected_before_relying_on_derived_templates(self):
        raw = [dict(job_id=str(i), submission_time=i+1, num_gpu=1) for i in range(7231)]
        raw[7167]["job_id"] = raw[5887]["job_id"]
        with patch.object(s.audit37.primary, "source_rows", lambda p: raw if p.name == s.CLOCK else []):
            with self.assertRaisesRegex(ValueError, "duplicated source"):
                s.check_inputs(Path("."), Path("."), {}, "sha", {}, {})

    def test_worker_runs_one_complete_stream_with_instrumentation(self):
        sequence = []

        @contextmanager
        def capture(out):
            sequence.append(out.name)
            yield
            sequence.append("closed")

        def replay(base, arena, cell, sha):
            sequence.append(cell.seed)

        modules = dict(task3_7_run=SimpleNamespace(replay=replay), task3_9_trace=SimpleNamespace(capture=capture))
        with TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            base = Path(directory)
            s.write_json(base/"freeze.json", dict(holdout_sha256=s.digest(Path(s.__file__)),
                                                   trace39_sha256=s.audit37.code("task3_9_trace")))
            sha = s.digest(base/"freeze.json")
            with self.assertRaises(ValueError):
                s.replay_one(base, s.ARENA, 0, "wrong")
            s.replay_one(base, s.ARENA, 0, sha)
            self.assertEqual(sequence, ["m30_l3_c6_free_s4101_share", 4101, "closed"])


if __name__ == "__main__":
    unittest.main()
