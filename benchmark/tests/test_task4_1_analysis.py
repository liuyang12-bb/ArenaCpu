"""Exercise Compact-relative contrasts, independent pairing and development selection."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from task2_8_prepare import digest, write_json
from task3_7_matrix import TRACE
import task4_1_analysis as analysis
import test_task4_0_analysis as fixtures


PLAN = dict(stage="dev", seeds=list(range(4001, 4005)), policies=["share", "compact", "density", "reclaim", "transfer"],
            mixes=[30], cells=20, jobs=2, capacity=4, primary=dict(**fixtures.LABELS, policy="density", control="share"))


def fixture(policy, seed):
    duration = {"share": 1500 if seed%2 else 3000, "compact": 1500, "density": 1200,
                "reclaim": 900, "transfer": 1800}[policy]
    return fixtures.fixture(policy, seed, [duration]*2, (0, 300) if policy == "density" else (0, 0))


@contextmanager
def synthetic():
    matrix = analysis.matrix
    with TemporaryDirectory() as tmp, patch.object(matrix.previous, "BASE", Path(tmp)/"old"):
        base = Path(tmp)/"dev"
        write_json(base/"freeze.json", PLAN)
        write_json(matrix.previous.BASE/"freeze.json", {"archived": True})
        write_json(matrix.previous.BASE/"holdout"/"freeze.json", {"share": True})
        files = {}
        for cell in matrix.cells(PLAN):
            path = matrix.folder(base, cell)
            if cell.policy == "share":
                src = matrix.source(base, cell)
                src.mkdir(parents=True)
                (src/TRACE).write_text(f"job_id\n{cell.seed}_a\n{cell.seed}_b\n", encoding="utf8")
            run, rows = fixture(cell.policy, cell.seed)
            run.manifest["freeze_sha256"] = digest(path.parent.parent/"freeze.json")
            write_json(path/"run.json", run.manifest)
            write_json(path/"jobs.json", list(run.jobs.values()))
            write_json(path/"metrics.json", run.metrics)
            with gzip.open(path/"rounds.jsonl.gz", "wt", encoding="utf8") as stream:
                for row in rows:
                    print(json.dumps(row), file=stream)
            files[path.name] = {k:digest(path/k) for k in ("jobs.json", "run.json", "metrics.json", "rounds.jsonl.gz")}
        write_json(base/"audit.json", dict(complete_matrix=True, freeze_sha256=digest(base/"freeze.json"), files=files))
        yield base


class PairedAnalysis41(unittest.TestCase):
    def test_controls_and_inherited_pairing_contract(self):
        contrasts = analysis.comparisons(PLAN["policies"])
        self.assertEqual(len(contrasts), 7)
        self.assertIn(("compact", "share"), contrasts)
        self.assertIn(("transfer", "compact"), contrasts)
        self.assertNotIn(("share", "compact"), contrasts)
        self.assertNotIn(("transfer", "native"), contrasts)
        self.assertEqual(len(analysis.comparisons(("share", "compact", "reclaim"))), 3)
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            analysis.comparisons(("share", "density"))

    def test_phase_accounting_and_both_denominators(self):
        groups = {}
        for seed in PLAN["seeds"]:
            groups[seed] = {}
            for policy in PLAN["policies"]:
                run, rows = fixture(policy, seed)
                analysis.previous.account(run, rows, PLAN["capacity"])
                groups[seed][policy] = run
        original = analysis.previous.comparisons
        tables = analysis.analyze_group(fixtures.LABELS, groups, PLAN)
        self.assertIs(original, analysis.previous.comparisons)
        self.assertEqual(len(tables["pairs"]), 28)
        results = {(r["policy"], r["control"]):r for r in tables["summary"]}
        share = results["density", "share"]
        self.assertAlmostEqual(share["mean_jct_gain_pct"], 100*1050/2250)
        self.assertEqual(share["mean_jct_gain_pct_lo95"], 20)
        self.assertEqual(share["mean_jct_gain_pct_hi95"], 60)
        self.assertEqual(share["p95_jct_gain_pct"], 60)
        self.assertEqual(share["mean_queue_reduction_s"], -150)
        self.assertEqual(share["submission_mean_waiting"], .5)
        self.assertAlmostEqual(share["submission_pp"]+share["drain_pp"], share["mean_jct_gain_pct"])
        self.assertTrue(share["descriptive_intervals"])
        compact = results["density", "compact"]
        self.assertEqual(compact["mean_jct_gain_pct"], 20)
        self.assertFalse(compact["meets_target"])
        groups[4001]["compact"].jobs["job_0"]["input_iter"] += 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            analysis.analyze_group(fixtures.LABELS, groups, PLAN)

    def test_archive_digests_and_selection(self):
        with synthetic() as base:
            meta = analysis.analyze(base)
            self.assertEqual(meta["runs"], 20)
            self.assertEqual(meta["primary"]["policy"], "density")
            self.assertEqual(analysis.matrix.selection(base)["winner"], "reclaim")
            self.assertEqual(meta["output_sha256"]["summary.csv"], digest(base/"summary.csv"))
            cell = analysis.matrix.Cell(30, 3, 6, 4001, "compact")
            write_json(analysis.matrix.folder(base, cell)/"jobs.json", [])
            with self.assertRaisesRegex(ValueError, "after audit"):
                analysis.analyze(base)


if __name__ == "__main__":
    unittest.main()
