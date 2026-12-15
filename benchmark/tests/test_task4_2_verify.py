"""Task 4.2 independent recomputation, source group integrity and stage selection."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from task2_8_prepare import digest, read_json, write_json
from task3_3_load import write_csv
import task4_2_verify as verifier
import test_task4_2_analysis as fixtures


def alter_summary(base, field, value):
    """Rehash the edited output so that the independent numerical check must detect the change."""
    path = base/"summary.csv"
    rows = verifier.prior.table(path)
    row, = [r for r in rows if (r["mix"], r["policy"], r["control"]) == ("30", "swap", "transfer")]
    row[field] = value
    write_csv(path, rows)
    saved = read_json(base/"analysis.json")
    saved["output_sha256"]["summary.csv"] = digest(path)
    write_json(base/"analysis.json", saved)


class Verify42(unittest.TestCase):
    def test_test_recomputes_all_contrasts(self):
        with fixtures.synthetic("test") as (base, plan), patch.object(verifier.matrix, "verify", return_value=plan):
            fixtures.analysis.analyze(base)
            _, ids, means = verifier.verify_stage(base, None, "test")
            self.assertEqual(set(ids), set(plan["seeds"]))
            self.assertEqual(means["swap"], 900)
            self.assertEqual(means["transfer"], 1800)
            self.assertEqual(means["share"], 2000)
            alter_summary(base, "mean_jct_gain_pct_lo95", 18)
            with self.assertRaisesRegex(ValueError, "mean_jct_gain_pct_lo95"):
                verifier.verify_stage(base, None, "test")

    def test_stream_rejects_synthetic_limits(self):
        with fixtures.synthetic("stream") as (base, plan), patch.object(verifier.matrix, "verify", return_value=plan):
            fixtures.analysis.analyze(base)
            with patch.object(verifier.prior, "draws", side_effect=AssertionError("No stream draws")):
                verifier.verify_stage(base, None, "stream")
            alter_summary(base, "p95_queue_reduction_s_hi95", 0)
            with self.assertRaisesRegex(ValueError, "Single-window"):
                verifier.verify_stage(base, None, "stream")

    def test_source_pairs_and_test_overlap(self):
        dev = {4001:["a"]}
        old = {4201:["b"], 4202:["c"]}
        pressure = {4301:["b", "c"]}
        new = {4401:["d"], 4402:["e"], 4403:["f"]}
        stream = {4501:["d", "e", "f"]}
        counts = verifier.check_sources(dev, new, stream, old, pressure)
        self.assertEqual(counts["test"], counts["stream"])
        self.assertEqual(counts["pressure"], counts["recheck"])
        with self.assertRaisesRegex(ValueError, "previously used"):
            verifier.check_sources(dev, {4401:["a"]}, stream, old, pressure)
        with self.assertRaisesRegex(ValueError, "stream source"):
            verifier.check_sources(dev, new, {4501:["f", "e", "d"]}, old, pressure)
        with self.assertRaisesRegex(ValueError, "source pair"):
            verifier.check_sources(dev, new, stream, old, {4301:["c", "b"]})

    def test_selection_ignores_controls_and_checks_every_stage(self):
        means = {**dict.fromkeys(verifier.matrix.ARMS, 900), "transfer": 600}
        pick = dict(winner=verifier.matrix.ARMS[0], means={k: means[k] for k in verifier.matrix.ARMS})
        ids = dict(dev={4001:["a"]}, recheck={4201:["b"], 4202:["c"]}, pressure={4301:["b","c"]},
                   test={4401:["d"]}, stream={4501:["d"]})
        plans = {name:dict(primary=dict(policy=pick["winner"]), selection=pick) for name in ids}

        def stage(base, arena, name):
            return plans[name], ids[name], means

        with patch.object(verifier, "verify_stage", side_effect=stage), \
                patch.object(verifier.matrix, "selection", return_value=pick), patch("builtins.print"):
            self.assertEqual(verifier.verify(Path("unused")), pick["winner"])
            plans["pressure"]["primary"]["policy"] = "transfer"
            with self.assertRaisesRegex(ValueError, "pressure"):
                verifier.verify(Path("unused"))


if __name__ == "__main__":
    unittest.main()
