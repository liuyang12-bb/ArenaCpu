from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from task4_0_score import progress,gains,preview
from task4_0_audit import policy_checks
from task4_0_matrix import cells,folder
try:
    from task4_0_policy import Completion
except ModuleNotFoundError as problem:
    if problem.name!="scipy":
        raise
    Completion=None


class Scores(unittest.TestCase):
    def test_cap_and_tune(self):
        self.assertAlmostEqual(progress(60,2,8,40),60/660)
        self.assertAlmostEqual(progress(900,2,1,10),290/1500)
        for value in (0,-1):
            with self.assertRaises(ValueError):
                progress(value,1,1,0)
        with self.assertRaises(ValueError):
            progress(1,1,1,300)

    def test_marginal_value(self):
        self.assertLess(progress(8000,1,2,0),progress(800,1,2,0))
        self.assertEqual(gains(.5,.3,1,False),0)
        self.assertAlmostEqual(gains(.5,.7,4,True),.05)
        self.assertAlmostEqual(gains(.5,.7,4,False),.2)

    def test_preview_solve_in_alias_order_and_skip_conflict(self):
        class Table(dict):
            positions={"b":["N"],"a":["N"]}
            counts={"N":{"a":1,"b":1}}
            def refresh(self):
                pass
        node={"x":{"used_job_id":"a"},"y":{"used_job_id":"b"}}
        table=Table(N=node)
        records={j:dict(job=j,model_key="w",template=j,k_samples_per_s=3,requested_gpus=1) for j in "ab"}
        host=Obj(node_share=lambda cap,used,w:(6*w*cap/used,62.5*w*cap/used))
        solver=Mock(return_value=[(9,62.5),(3,62.5)])
        b=Obj(e=Obj(records=records,capacity={"N":(2,"n")},host=host,tune=lambda n:10*n),
              values={j:(2,3000,0,0) for j in records},
              rates={"w":{"1_g_1_n_1_d":(5,True)}},ri=Obj(node_pool={"N":Obj(gpu_type="g")}),
              host=Obj(planner=Obj(solve=solver)),predictor=Obj(limit=lambda rec,alloc:alloc[0][2]/3),
              prior_slots={"N":{"x":"a","y":""}},stats=Counter())
        self.assertAlmostEqual(preview(b,table,set()),(3*300+290)/3600)
        self.assertEqual([v[1] for v in solver.call_args.args[1]],["a","b"])
        self.assertAlmostEqual(preview(b,table,{"b"}),1200/3600)
        solver.assert_called_once()
        self.assertEqual(b.prior_slots["N"]["y"],"")

    def test_audit_rejects_extra_search(self):
        with self.assertRaises(ValueError):
            policy_checks("share",dict(alternate_attempts=1))
        stats=dict(arrival_batches=3,slot_decisions=5,positive_gpu_trials=1,fit_service_calls=3,
                   fit_multiple=2,preview_candidates=3)
        with self.assertRaises(ValueError):
            policy_checks("joint",stats)
        policy_checks("joint",dict(stats,preview_candidates=4))

    def test_archive_does_not_shadow_new_native(self):
        base=Path("out")
        design=dict(seeds=[3901,4001],mixes=[30],policies=["share","native","compact"])
        paths=[folder(base,c) for c in cells(design)]
        self.assertEqual(len(set(paths)),6)
        self.assertFalse(paths[1].is_relative_to(base))
        self.assertTrue(paths[4].is_relative_to(base))


@unittest.skipIf(Completion is None,"Requires Arena environment")
class Policy(unittest.TestCase):
    def test_current_remaining_priority(self):
        b=Completion.__new__(Completion)
        b.values={1:(2,100,0,1),2:(4,200,0,4)}
        self.assertGreater(b.priority(Obj(uuid=1)),b.priority(Obj(uuid=2)))

    def test_single_proposal_and_restoration(self):
        b=Completion.__new__(Completion)
        old=Obj(gpu_type="v",gpu_num=2)
        job=Obj(uuid=1,resource_quota=old)
        b.s=Obj(submit_init_job_queue=[job],_get_best_locality=lambda n,g:[n],
                _is_alloc_feasible=lambda *a:True,_is_sufficient=lambda *a:True)
        b.targets={1:("g",4)}
        b.arm="compact"
        b.stats=Counter()
        calls=[]
        def attempt(table,candidate,g,l):
            calls.append((candidate.resource_quota,g,l))
            return False,None,g
        with patch.dict(sys.modules,scheduler=Obj(ResourceQuota=lambda *a:a)):
            self.assertEqual(b.first(attempt,None,job,7,3),(False,None,7))
            self.assertEqual(calls,[((1,2,"g",[2]),7,3)])
            self.assertIs(job.resource_quota,old)
            b.s.submit_init_job_queue=[]
            b.first(attempt,None,job,7,3)
            self.assertIs(calls[-1][0],old)
            self.assertEqual(b.stats["first_proposals"],1)
