"""Frozen Priority check on old continuous windows, without running Arena in tests."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
from task2_8_prepare import digest, write_json
from task3_1_analysis import INPUTS
import task4_2_audit as audit
import task4_2_policy as policy
import task4_2_priority_check as priority
import task4_2_run as replay
import task4_2_stream_check as check


class StreamCheck(unittest.TestCase):
    def test_old_inputs_and_unchanged_priority_worker(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            frozen = dict(schedule=[c._asdict() for c in check.CELLS], modules={})
            write_json(base/"freeze.json",frozen)
            sha = digest(base/"freeze.json")
            original = policy.Adaptive
            calls = []

            def inspect_worker(root, arena, cell, freeze):
                self.assertEqual(check.m.source(root,cell), check.original.source(check.ARCHIVE,cell))
                self.assertEqual(check.m.folder(root,cell).parent,base/"runs")
                self.assertEqual(freeze, sha)
                self.assertTrue(issubclass(policy.Adaptive, original))
                self.assertEqual(policy.Adaptive is original, cell.policy == "balance")
                calls.append(cell)

            with patch.object(replay,"execute",side_effect=inspect_worker):
                for i in range(len(check.CELLS)):
                    check.one(base,None,i,sha)
            self.assertEqual(tuple(calls), check.CELLS)
            self.assertIs(policy.Adaptive,original)

    def test_audits_preserve_both_checks_and_map_share_to_stream(self):
        base = Path("synthetic")
        cells = check.CELLS[:2]
        plan = dict(jobs=320, inputs={check.source(base,c).name:{"jobs":320} for c in cells})
        routine = audit.check_moves

        def inspect(cell, root, jobs, refs, archive):
            share = cell._replace(policy="share")
            self.assertEqual(check.m.folder(root,share),check.original.folder(check.ARCHIVE,share))
            self.assertEqual(check.m.source(root,cell),check.original.source(check.ARCHIVE,cell))
            self.assertIs(audit.check_moves, priority.verify_moves if cell.policy=="priority" else routine)
            audit.policy_checks(cell.policy, dict(slot_decisions=1))
            return {"run":cell.policy},{}

        with patch.object(audit,"inspect",side_effect=inspect):
            for cell in cells:
                row, _ = check.inspect(cell, base, plan)
                self.assertEqual(row["run"],cell.policy)
        self.assertIs(audit.check_moves,routine)

    def test_pooled_and_source_split_use_matched_jobs(self):
        def job(seconds):
            return dict(dict.fromkeys(INPUTS,1),job="j",jct_s=seconds,queue_s=0)
        samples = {p:{s:[job(t)] for s in check.SEEDS} for p,t in
                   (("share",3000),("compact",2400),("balance",1800),("priority",1500))}
        samples["priority"][4104][0]["jct_s"] = 900
        summary, pairs, subsets = check.summarize(samples)
        self.assertEqual((len(summary),len(pairs),len(subsets)),(5,20,10))
        row, = [r for r in summary if r["control"]=="balance"]
        self.assertAlmostEqual(row["gain_pct"],25)
        self.assertEqual(row["wins"],4)
        self.assertEqual({r["seed"] for r in pairs if r["source_group"]=="other_source"},{4103,4104})
        samples["balance"][4101][0]["batch"] = 99
        with self.assertRaisesRegex(ValueError,"Changed input"):
            check.summarize(samples)


if __name__ == "__main__":
    unittest.main()
