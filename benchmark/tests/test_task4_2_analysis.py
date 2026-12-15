"""Task 4.2 paired controls, three-window descriptions and one-window point estimates."""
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
import task4_2_analysis as analysis
import test_task4_0_analysis as fixtures


def plan(stage="test"):
    seeds = {"dev": [4001, 4002, 4003, 4004], "test": [4401, 4402, 4403], "stream": [4501]}[stage]
    policies = ["share", "compact", "transfer", "cross", "swap", "balance", "burst"]
    mixes = [30, 90] if stage == "test" else [30]
    return dict(stage=stage, seeds=seeds, policies=policies, mixes=mixes, cells=len(seeds)*len(policies)*len(mixes),
                jobs=2, capacity=4, primary=dict(**fixtures.LABELS, policy="cross", control="share"))


def fixture(policy, seed):
    time = {"share": 1500 if seed%2 else 3000, "compact": 1500, "transfer": 1800,
            "cross": 1200, "swap": 900, "balance": 1500, "burst": 1800}[policy]
    return fixtures.fixture(policy, seed, [time]*2, (0, 300) if policy == "cross" else (0, 0))


def group(design):
    groups = {}
    for s in design["seeds"]:
        groups[s] = {}
        for p in design["policies"]:
            run, rows = fixture(p, s)
            analysis.ledger.account(run, rows, design["capacity"])
            groups[s][p] = run
    return groups


@contextmanager
def synthetic(stage="dev"):
    def folder(base, c):
        root = base if c.policy in matrix.ARMS else base/"archive"
        return root/"runs"/f"{c.mix}_{c.seed}_{c.policy}"

    def source(base, c):
        return base/"inputs"/f"{c.mix}_{c.seed}"

    matrix = analysis.matrix
    design = plan(stage)
    with TemporaryDirectory() as tmp, patch.multiple(matrix, folder=folder, source=source):
        base = Path(tmp)
        write_json(base/"freeze.json", design)
        write_json(base/"archive"/"freeze.json", dict(archive=True))
        files = {}
        for cell in matrix.cells(design):
            if cell.policy == "share":
                src = source(base, cell)
                src.mkdir(parents=True)
                (src/TRACE).write_text(f"job_id\n{cell.seed}_a\n{cell.seed}_b\n", encoding="utf8")
            path = folder(base, cell)
            run, rows = fixture(cell.policy, cell.seed)
            run.manifest["mix"] = cell.mix
            run.manifest["freeze_sha256"] = digest(path.parent.parent/"freeze.json")
            write_json(path/"run.json", run.manifest)
            write_json(path/"jobs.json", list(run.jobs.values()))
            write_json(path/"metrics.json", run.metrics)
            with gzip.open(path/"rounds.jsonl.gz", "wt", encoding="utf8") as stream:
                for row in rows:
                    print(json.dumps(row), file=stream)
            files[path.name] = {n:digest(path/n) for n in ("jobs.json", "run.json", "metrics.json", "rounds.jsonl.gz")}
        write_json(base/"audit.json", dict(complete_matrix=True, freeze_sha256=digest(base/"freeze.json"), files=files))
        yield base, design


class Analysis42(unittest.TestCase):
    def test_three_controls_and_phase_accounting(self):
        design = plan()
        contrasts = analysis.comparisons(design["policies"])
        self.assertEqual(len(contrasts), 15)
        self.assertIn(("transfer", "compact"), contrasts)
        self.assertEqual({p for p, c in contrasts if c == "transfer"}, set(analysis.matrix.ARMS))
        groups = group(design)
        original = analysis.ledger.draws
        tables = analysis.analyze_group(fixtures.LABELS, groups, design)
        self.assertIs(original, analysis.ledger.draws)
        rows = {(r["policy"], r["control"]):r for r in tables["summary"]}
        row = rows["cross", "share"]
        self.assertTrue(row["descriptive_intervals"])
        self.assertEqual((row["pairs"], row["target_hits"]), (3, 1))
        self.assertEqual(row["mean_jct_gain_pct"], 40)
        self.assertEqual(row["mean_jct_gain_pct_lo95"], 20)
        self.assertEqual(row["mean_jct_gain_pct_hi95"], 60)
        self.assertEqual(row["p95_jct_gain_pct"], 60)
        self.assertEqual(row["mean_queue_reduction_s"], -150)
        self.assertAlmostEqual(row["submission_pp"]+row["drain_pp"], 40)
        self.assertAlmostEqual(rows["cross", "transfer"]["mean_jct_gain_pct"], 100/3)
        self.assertEqual(rows["cross", "compact"]["mean_jct_gain_pct"], 20)
        groups[4401]["transfer"].jobs["job_0"]["batch"] += 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            analysis.analyze_group(fixtures.LABELS, groups, design)

    def test_one_window_never_draws_intervals(self):
        design = plan("stream")
        with patch.object(analysis, "draws", side_effect=AssertionError("No bootstrap for one window")):
            tables = analysis.analyze_group(fixtures.LABELS, group(design), design)
        for row in tables["summary"]:
            self.assertIsNone(row["lower95_exceeds_target"])
            self.assertTrue(all(v is None for k, v in row.items() if k.endswith(("_lo95", "_hi95"))))
            self.assertIsNotNone(row["mean_jct_gain_pct"])

    def test_development_selection_and_archive_hashes(self):
        with synthetic() as (base, _):
            meta = analysis.analyze(base)
            self.assertEqual(meta["runs"], 28)
            self.assertEqual(analysis.matrix.selection(base)["winner"], "swap")
            self.assertEqual(meta["output_sha256"]["summary.csv"], digest(base/"summary.csv"))
            write_json(base/"archive"/"runs"/"30_4001_transfer"/"jobs.json", [])
            with self.assertRaisesRegex(ValueError, "after audit"):
                analysis.analyze(base)


if __name__ == "__main__":
    unittest.main()
