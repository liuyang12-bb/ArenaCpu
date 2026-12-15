from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
from task4_1_exchange import Exchange, allowed, density

try:
    from task4_1_policy import Optimizer
except ModuleNotFoundError as exc:
    if exc.name!="scipy":
        raise
    Optimizer=None


class Objective(unittest.TestCase):
    def test_density_cap_and_delay(self):
        self.assertAlmostEqual(density(600,2,1,10),290/900/2**.5)
        self.assertEqual(density(100,2,1,0),density(100,2,10,40))
        self.assertLess(density(8000,1,1,0),density(800,1,1,0))
        self.assertGreater(density(800,1,1,0),density(800,1,1,40))
        for args in [(0,1,1,0),(1,0,1,0),(1,1,-1,0),(1,1,1,300)]:
            with self.assertRaises(ValueError):
                density(*args)

    def test_need_both_contention_and_two_steps(self):
        self.assertTrue(allowed("grow",1,2,8))
        self.assertTrue(allowed("htc",0,1,0))
        for args in [("grow",2,2,8),("htc",0,2,9),("grow",0,3,8),("preempt",0,1,0)]:
            self.assertFalse(allowed(*args))

    def test_priority_with_opportunity_cost_and_gpu_constraint(self):
        def job(uid,g,n):
            return Obj(uuid=uid,resource_quota=Obj(gpu_type=g,gpu_num=n,locality=[n]))
        q=[job("a","g",2),job("b","g",2),job("c","v",1),job("d","g",1)]
        table=Obj(refresh=lambda:None,totals={"g":0,"v":1})
        sched=Obj(running_job_queue=q,supported_gpu_types=["g","v"],disable_htc=False,
                  _is_alloc_feasible=lambda *a:True,_get_best_locality=lambda n,g:[n])
        def value(j,g,n,loc):
            return {"a":n*.1,"b":n*.01,"c":.9 if g=="g" else .02,"d":.2*n}[j]
        policy=Obj(s=sched,ri=Obj(get_crs_table=lambda:table),utility=value,arm="reclaim")
        x=Exchange(policy)
        x.reset()
        x.shortlist()
        self.assertEqual(x.candidate[:3],(q[3],q[1],"grow"))
        policy.arm="transfer"
        x.reset()
        x.shortlist()
        self.assertEqual(x.candidate[:3],(q[2],q[1],"htc"))
        x.invalidate()
        x.busy.add("b")
        x.shortlist()
        self.assertEqual(x.candidate[1],q[0])
        x.reset()
        table.totals["g"]=1
        x.shortlist()
        self.assertIsNone(x.candidate)

    def test_only_committed_candidate_costs_two_steps(self):
        job=Obj(uuid="buyer")
        s=Obj(disable_scaling=False,_job_upgrade_search=Mock(return_value=(True,{} ,1,9)),
              _running_jobs_upgrade_trial=Mock())
        p=Obj(s=s,ri=Obj(apply_sched=Mock()),stats=Counter(),in_upgrade=True)
        x=Exchange(p)
        with patch.dict(sys.modules,scheduler=Obj(MAX_UPGRADE_STEP_NUM=10,INFEASIBLE_THR=-1e9)):
            x.install()
        s._running_jobs_upgrade_trial()
        x.steps=7
        x.ready=True
        x.candidate=(job,Obj(uuid="seller"))
        pair={}
        x.proposal=(pair,dict(cards=2,kind="grow"))
        p.ri.apply_sched({})
        self.assertEqual(x.steps,8)
        self.assertFalse(x.moves)
        x.candidate=(job,Obj(uuid="seller"))
        x.proposal=(pair,dict(cards=2,kind="grow"))
        p.ri.apply_sched(pair)
        self.assertEqual(x.steps,10)
        self.assertEqual(p.stats["pair_cards"],2)
        self.assertEqual(x.busy,{"buyer","seller"})
        self.assertEqual(s._job_upgrade_search(job,19,2),(False,None,-1e9,19))
        s._running_jobs_upgrade_trial()
        self.assertEqual(x.steps,0)
        self.assertFalse(x.busy)


@unittest.skipIf(Optimizer is None,"Requires Arena dependencies")
class Integration(unittest.TestCase):
    def test_unsupported_rate_and_retained_slots(self):
        opt=Optimizer.__new__(Optimizer)
        opt.e=Obj(records={"a":dict(job="x",model_key="m")},tune=lambda w:10*w)
        opt.alloc={"x":("g",2)}
        opt.rates={"m":{"1_g_1_n_1_d":(10,), "1_v_1_n_1_d":(10,)}}
        opt.score_cache={}
        opt.values={"a":(5,900,0,2)}
        self.assertIsNone(opt.utility("a","u",1,[1]))
        self.assertEqual(opt.utility("a","g",1,[1]),density(900,5,2,0))
        self.assertEqual(opt.utility("a","v",1,[1]),density(900,5,2,10))

    def test_restore_policy_after_failure(self):
        opt=Optimizer.__new__(Optimizer)
        opt.arm="transfer"
        with patch("task4_0_policy.Completion.first",side_effect=ValueError):
            with self.assertRaises(ValueError):
                opt.first()
        self.assertEqual(opt.arm,"transfer")
