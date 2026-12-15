"""Verify the anonymous probe differs from Balance only at its time-rejection gate."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
from task3_1_analysis import INPUTS
import task4_2_exchange as exchange
import task4_2_policy as policy
import task4_2_filter_probe as probe


def proposal(arm, gain, saved):
    """Use the actual acceptance branch with a stubbed feasible placement and prediction."""
    donor = SimpleNamespace(alias="donor",uuid="d")
    buyer = SimpleNamespace(alias="buyer",uuid="b",resource_quota=SimpleNamespace(gpu_type="a100"))
    slots = object()
    base = SimpleNamespace(fork=lambda:slots)

    def state(uid,table,overwrite_job=None):
        width = 1 if table is slots and uid=="d" and overwrite_job is not None else 2
        return "a100",width,[width],["node"]

    sched = SimpleNamespace(_get_job_rt_stat=state, _update_crs_table_after_job_shrink=lambda *a:None,
                            _is_alloc_feasible=lambda *a:True)
    p = SimpleNamespace(arm=arm,s=sched,stats=Counter(),e=SimpleNamespace(round=5))
    match = exchange.Matching(p)
    match.reset()
    match.candidate = buyer,donor,"grow","a100",1,0,base
    with patch.object(match,"place",return_value=(slots,4096)), patch.object(exchange,"layout"), \
            patch.object(exchange,"difference",return_value=(gain,saved,{"d":saved-1,"b":1})):
        result = match.propose(4096,256)
    return result, p.stats


def jobs(duration):
    common = dict.fromkeys(INPUTS,1)
    return {s:[dict(common,job=str(j),jct_s=duration,queue_s=0) for j in range(160)] for s in probe.SEEDS}


class FilterProbe(unittest.TestCase):
    def test_projection_changes_only_legacy_window_scope(self):
        plan = dict(seeds=list(probe.SEEDS),jobs=160,mixes=[30,90],policies=["balance","share"],
                    selection=dict(winner="unrelated"),inputs={})
        for c in probe.CELLS:
            for mix in (30,90):
                plan["inputs"][probe.m.source(probe.RECHECK,c._replace(mix=mix)).name] = dict(mix=mix)
        before = deepcopy(plan)
        with patch.object(probe.m,"build",return_value=plan):
            result = probe.build(probe.m.ARENA)
        self.assertEqual(before,plan)
        self.assertEqual(probe.m.cells(result),probe.CELLS)
        self.assertEqual(result["policies"],["unfiltered"])
        self.assertEqual(len(result["inputs"]),8)
        self.assertTrue(all(row["mix"]==30 for row in result["inputs"].values()))
        self.assertIsNone(result["selection"])
        self.assertEqual(result["parent_plan_sha256"],probe.fingerprint(plan))

    def test_worker_patches_both_lookup_sites_and_restores_on_error(self):
        original = exchange.kinds
        with self.assertRaises(KeyError):
            original(probe.ARM)
        with self.assertRaisesRegex(RuntimeError,"intentional"):
            with probe.without_filter():
                self.assertIs(exchange.kinds,policy.kinds)
                self.assertEqual(exchange.kinds(probe.ARM),original("balance"))
                for arm in probe.m.ARMS:
                    self.assertEqual(policy.kinds(arm),original(arm))
                raise RuntimeError("intentional")
        self.assertIs(original,exchange.kinds)
        self.assertIs(original,policy.kinds)

    def test_only_positive_progress_can_pass_the_relaxed_gate(self):
        for saved in (-1.,0.,1e-9,2.):
            filtered, stats = proposal("balance",.2,saved)
            with probe.without_filter():
                unfiltered, extra = proposal(probe.ARM,.2,saved)
            self.assertEqual(filtered is None, saved<=1e-9)
            self.assertEqual(stats["pair_time_rejected"], int(saved<=1e-9))
            self.assertTrue(unfiltered[0])
            self.assertEqual(extra["pair_time_rejected"],0)
            self.assertEqual(extra["pair_trials"],stats["pair_trials"])
        for arm in ("balance",probe.ARM):
            result, stats = proposal(arm,0.,20.)
            self.assertIsNone(result)
            self.assertEqual(stats["pair_preview_rejected"],1)

    def test_audit_rejects_hidden_filter_and_keeps_original_arms(self):
        def inspect(cell,*args):
            self.assertEqual(probe.auditor.KINDS[cell.policy],{"grow","swap","htc"})
            self.assertIn(cell.policy,probe.m.ARMS)
            probe.auditor.policy_checks(cell.policy,dict(pair_time_rejected=1,slot_decisions=1))
        with patch.object(probe.auditor,"inspect",inspect), self.assertRaisesRegex(ValueError,"time filter"):
            probe.inspect(probe.BASE,probe.CELLS[0],{},{})
        self.assertNotIn(probe.ARM,probe.auditor.KINDS)
        self.assertNotIn(probe.ARM,probe.m.ARMS)

    def test_pooled_effect_and_paired_identity(self):
        new,old = jobs(300),jobs(600)
        for row in new[probe.SEEDS[0]]:
            row["jct_s"] = 600
        summary,pairs = probe.compare("balance",probe.ARM,new,old)
        self.assertEqual(summary["gain_pct"],43.75)
        self.assertEqual(summary["wins"],7)
        self.assertEqual(summary["jobs"],1280)
        self.assertEqual(summary["p95_jct_s"],600)
        self.assertEqual(len(pairs),8)
        self.assertLessEqual(summary["lo95"],summary["gain_pct"])
        self.assertGreaterEqual(summary["hi95"],summary["gain_pct"])
        new[4201][0]["input_iter"] = 2
        with self.assertRaises(ValueError):
            probe.compare("balance",probe.ARM,new,old)
        del new[4201]
        with self.assertRaises(ValueError):
            probe.compare("balance",probe.ARM,new,old)

    def test_dispatch_only_probe_workers_in_new_tree(self):
        with TemporaryDirectory() as tmp, patch.object(probe,"verify"), patch.object(probe.subprocess,"run") as run, \
                redirect_stdout(io.StringIO()):
            base = Path(tmp)
            probe.write_json(base/"freeze.json",{})
            with self.assertRaisesRegex(ValueError,"two workers"):
                probe.run(base,workers=3)
            probe.run(base,workers=2)
            self.assertEqual(run.call_count,8)
            self.assertEqual({int(c.args[0][c.args[0].index("--index")+1]) for c in run.call_args_list},set(range(8)))
            for c in run.call_args_list:
                self.assertIn(str(base),c.args[0])
                self.assertEqual(c.kwargs["env"]["OPENBLAS_NUM_THREADS"],"1")
            for c in probe.CELLS:
                self.assertEqual(probe.m.folder(base,c).parent,base/"runs")


if __name__=="__main__":
    unittest.main()
