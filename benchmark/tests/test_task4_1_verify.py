"""Task 4.1 independent reaggregation, phase checks and winner consistency."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from task2_8_prepare import digest, read_json, write_json
from task3_3_load import write_csv
import task4_1_verify as verifier
import test_task4_1_analysis as fixtures


class Verification41(unittest.TestCase):
    def test_audited_synthetic_development_windows(self):
        with fixtures.synthetic() as base, patch.object(verifier.matrix, "verify", return_value=fixtures.PLAN):
            fixtures.analysis.analyze(base)
            _, ids, means = verifier.verify_stage(base, None, "dev")
            self.assertEqual(set(ids), set(fixtures.PLAN["seeds"]))
            self.assertEqual(means["compact"], 1500)
            self.assertEqual(means["reclaim"], 900)
            self.assertEqual(means["share"], 2250)
            cell = verifier.matrix.Cell(30, 3, 6, 4001, "density")
            write_json(verifier.matrix.folder(base, cell)/"jobs.json", [])
            with self.assertRaisesRegex(ValueError, "Changed"):
                verifier.verify_stage(base, None, "dev")

    def test_substituting_compact_effect_or_phase_even_with_rehashed_csv_fails(self):
        with fixtures.synthetic() as base, patch.object(verifier.matrix, "verify", return_value=fixtures.PLAN):
            fixtures.analysis.analyze(base)
            for field in ("mean_jct_gain_pct", "p95_jct_gain_pct_lo95", "target_hits", "submission_pp"):
                with self.subTest(field=field):
                    rows = verifier.prior.table(base/"summary.csv")
                    row, = [r for r in rows if r["policy"] == "reclaim" and r["control"] == "compact"]
                    original = row[field]
                    row[field] = float(row[field])+1
                    write_csv(base/"summary.csv", rows)
                    info = read_json(base/"analysis.json")
                    info["output_sha256"]["summary.csv"] = digest(base/"summary.csv")
                    write_json(base/"analysis.json", info)
                    with self.assertRaisesRegex(ValueError, field):
                        verifier.verify_stage(base, None, "dev")
                    row[field] = original
                    write_csv(base/"summary.csv", rows)

    def test_tie_precedence_and_stream_source_pair(self):
        means = dict.fromkeys(verifier.matrix.ARMS, 900)
        pick = dict(winner=verifier.matrix.ARMS[0], means=means)
        holdout = dict(selection=pick, primary=dict(policy=pick["winner"]))
        results = [({}, {4001:["d"]}, means), (holdout, {4201:["a"], 4202:["b"]}, {}),
                   (holdout, {4301:["a", "b"]}, {})]
        with patch("builtins.print"), patch.object(verifier.matrix, "selection", return_value=pick), \
                patch.object(verifier, "verify_stage", side_effect=results):
            self.assertEqual(verifier.verify(Path("synthetic")), pick["winner"])
        results[-1] = (holdout, {4301:["b", "a"]}, {})
        with patch.object(verifier, "verify_stage", side_effect=results), \
                self.assertRaisesRegex(ValueError, "source pair"):
            verifier.verify(Path("synthetic"))
        results[-1] = (holdout, {4301:["a", "b"]}, {})
        pick["winner"] = verifier.matrix.ARMS[-1]
        with patch.object(verifier.matrix, "selection", return_value=pick), \
                patch.object(verifier, "verify_stage", side_effect=results), \
                self.assertRaisesRegex(ValueError, "Selection"):
            verifier.verify(Path("synthetic"))


if __name__ == "__main__":
    unittest.main()
