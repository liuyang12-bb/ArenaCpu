"""Independent checks for the three-stage Task 4.0 result bundle, using synthetic jobs."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from task3_3_load import write_csv
import task4_0_verify as verifier
import test_task4_0_analysis as fixtures


class Verification40(unittest.TestCase):
    def test_window_pooled_tables_intervals_and_tampered_hit_count(self):
        groups = fixtures.windows()
        plan = fixtures.PLAN
        data = {(30, p, seed):list(run.jobs.values()) for seed, group in groups.items() for p, run in group.items()}
        tables = fixtures.analysis.analyze_group(dict(**fixtures.LABELS, stage="stream"), groups, plan)
        main, = [r for r in tables["summary"] if r["policy"] == "new" and r["control"] == "share"]
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name, rows in tables.items():
                write_csv(base/(name+".csv"), rows)
            metadata = dict(primary=main.copy())
            verifier.verify_table(base, plan, metadata, data)
            self.assertEqual(main["target_hits"], 2)
            main["target_hits"] += 1
            write_csv(base/"summary.csv", tables["summary"])
            with self.assertRaisesRegex(ValueError, "target_hits"):
                verifier.verify_table(base, plan, metadata, data)
            main["target_hits"] -= 1
            main["p95_jct_gain_pct_lo95"] -= 1
            write_csv(base/"summary.csv", tables["summary"])
            with self.assertRaisesRegex(ValueError, "p95_jct_gain_pct_lo95"):
                verifier.verify_table(base, plan, metadata, data)

    def test_resample_preserves_whole_blocks_for_nearest_rank(self):
        jobs = [[dict(jct_s=t, queue_s=t-300) for t in [300, 600]],
                [dict(jct_s=t, queue_s=t-300) for t in [1200, 3000]]]
        sample = verifier.resample(jobs, verifier.np.array([[0, 0], [0, 1], [1, 1]]))
        self.assertEqual(sample["p95_jct"].tolist(), [600, 3000, 3000])
        self.assertEqual(sample["mean_queue"].tolist(), [150, 975, 1800])

    def test_stream_reuses_pairs_but_test_is_disjoint(self):
        dev, test, stream = {1:["a"]}, {3:["b"], 4:["c"]}, {5:["b", "c"]}
        self.assertEqual(verifier.check_sources(dev, test, stream), {"dev":1, "test":2, "stream":2})
        with self.assertRaisesRegex(ValueError, "overlap"):
            verifier.check_sources({1:["c"]}, test, stream)
        with self.assertRaisesRegex(ValueError, "source pair"):
            verifier.check_sources(dev, test, {5:["c", "b"]})
        with self.assertRaisesRegex(ValueError, "overlapping"):
            verifier.check_sources(dev, test, {5:["b", "b"]})

    def test_test_set_cannot_reselect_the_winner(self):
        means = dict.fromkeys(verifier.matrix.ARMS, 900)
        wrong = dict(winner=verifier.matrix.ARMS[-1], means=means)
        trial = dict(selection=wrong, primary=dict(policy=wrong["winner"]))
        mocked = [({}, {1:["a"]}, means), (trial, {2:["x"], 3:["y"]}, {}), (trial, {4:["x","y"]}, {})]
        with patch.object(verifier, "verify_stage", side_effect=mocked), \
                patch.object(verifier.matrix, "selection", return_value=wrong):
            with self.assertRaisesRegex(ValueError, "Selection"):
                verifier.verify(Path("synthetic"))


if __name__ == "__main__":
    unittest.main()
