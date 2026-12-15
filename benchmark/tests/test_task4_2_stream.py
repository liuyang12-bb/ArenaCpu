"""Verify Task 4.2 source exclusions, uniform timing and one process per full stream."""
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task4_0_stream as old
import task4_2_stream as s


def fixture():
    def row(uid, t, gpu=1):
        return dict(job_id=uid, num_gpu=str(gpu), submission_time=str(t), duration="900")
    formal = {"known"}
    dummy = [row("known", 10)] + [row(f"prior_{j}", 50) for j in range(2048)]
    # The unused dummy suffix also includes small requests beyond the first 2048 templates.
    dummy += [row(f"test_{j}", 80, (1, 2, 4, 8, 16)[j % 5]) for j in range(1280, 1760)]
    early = [row(f"early_{j}", 100+j) for j in range(7168)]
    distractors = [row("early_100", 1945572), row("known", 1945572),
                   row("prior_2047", 1945572), row("not_small", 1945572, 8)]
    late = [row(f"test_{j}", 1945572+j, (1, 2, 4)[j % 3]) for j in range(1825)]
    return formal, dummy, early+distractors+late


class Stream42(unittest.TestCase):
    def test_window_and_paths(self):
        self.assertEqual(s.SOURCE_SEEDS, (4401, 4402, 4403))
        self.assertEqual(s.CELLS, ((30, 3, 6, False, 4501, "share"),))
        self.assertEqual((s.OFFSET, s.END, s.JOBS, s.BLOCK), (1280, 1760, 480, 160))
        self.assertEqual(s.inputs(s.BASE, s.CELLS[0]).name, "m30_l3_s4501")
        self.assertEqual(s.folder(s.BASE, s.CELLS[0]).name, "m30_l3_c6_free_s4501_share")

    def test_preserve_order_and_cutoff_including_unused_dummy_rows(self):
        official, dummy, clocks = fixture()
        rows, positions, summary = s.selected(official, dummy, clocks)
        self.assertEqual(positions, list(range(7172+1280, 7172+1760)))
        self.assertEqual(rows, clocks[7172+1280:7172+1760])
        self.assertEqual(rows[0]["job_id"], "test_1280")
        self.assertEqual(rows[-1]["job_id"], "test_1759")
        self.assertEqual(summary["unused_dummy_cards"], {k: 96 for k in ("1", "2", "4", "8", "16")})
        self.assertEqual(summary["used_dummy_overlap"], 0)
        self.assertEqual(summary["previous_late_overlap"], 0)
        self.assertEqual(summary["previous_late_sha256"], s.fingerprint(s.as_csv(clocks[7172:7172+1280])))
        self.assertEqual(summary["eligible"], 1825)
        self.assertEqual(summary["remaining_after_selection"], 65)

    def test_exclusion_is_based_on_used_templates_only(self):
        official, dummy, clocks = fixture()
        dummy[1]["job_id"] = "test_000"
        clocks[7172]["job_id"] = "test_000"
        with self.assertRaisesRegex(ValueError, "eligible"):
            s.selected(official, dummy, clocks)
        official, dummy, clocks = fixture()
        dummy[3]["job_id"] = "early_777"
        with self.assertRaisesRegex(ValueError, "prior IDs"):
            s.selected(official, dummy, clocks)

    def test_do_not_silently_reorder_deduplicate_or_drop_jobs(self):
        for change in [dict(job_id="test_2"), dict(duration="0"), dict(submission_time="1948000")]:
            with self.subTest(change=change):
                official, dummy, clocks = fixture()
                clocks[7173+1280].update(change)
                with self.assertRaises(ValueError):
                    s.selected(official, dummy, clocks)

    def test_combined_clock_spans_both_boundaries_without_reset(self):
        self.assertIs(s.uniform, old.uniform)
        self.assertIs(s.arrivals, old.arrivals)
        rows = [dict(job_id=f"j_{i}", num_iteration=str(100+i), num_gpu="2",
                     submission_time=str(i % 160), deadline=str(Decimal(i % 160)+Decimal("100.75")))
                for i in range(480)]
        compressed, n = s.uniform(rows, 3*128*300000*38+1)
        self.assertEqual(n, 39)
        for boundary in (160, 320):
            self.assertLess(int(compressed[boundary-1]["submission_time"]), int(compressed[boundary]["submission_time"]))
        self.assertEqual([x["job_id"] for x in rows], [x["job_id"] for x in compressed])
        for src, dst in zip(rows, compressed, strict=True):
            self.assertEqual(src["num_iteration"], dst["num_iteration"])
            self.assertEqual(Decimal(dst["deadline"])-int(dst["submission_time"]), Decimal("100.75"))
        counts = s.arrivals(compressed, n)
        self.assertEqual((sum(counts), min(counts), max(counts)), (480, 12, 13))
        _, jobs = s.audit37.primary.window(compressed, 0, n)
        self.assertEqual([sum(t == i for t, _ in jobs.values()) for i in range(n)], counts)

    def test_one_instrumented_replay_per_concatenated_trace(self):
        calls = []

        @contextmanager
        def capture(out):
            calls.append(out.name)
            yield
            calls.append("closed")

        def run(base, arena, cell, sha):
            calls.append(cell.seed)

        modules = dict(task3_7_run=SimpleNamespace(replay=run), task3_9_trace=SimpleNamespace(capture=capture))
        with TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            base = Path(directory)
            s.write_json(base/"freeze.json", dict(trace39_sha256=s.audit37.code("task3_9_trace"),
                                                   holdout_sha256=s.digest(Path(s.__file__))))
            sha = s.digest(base/"freeze.json")
            with self.assertRaises(ValueError):
                s.replay_one(base, s.ARENA, 0, "stale")
            with self.assertRaises(ValueError):
                s.replay_one(base, s.ARENA, 1, sha)
            s.replay_one(base, s.ARENA, 0, sha)
        self.assertEqual(calls, ["m30_l3_c6_free_s4501_share", 4501, "closed"])


if __name__ == "__main__":
    unittest.main()
