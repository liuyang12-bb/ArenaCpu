from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
from unittest import TestCase,skipIf
from unittest.mock import patch,Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from task4_2_score import admission,eta,difference
from task4_2_exchange import Matching,kinds
try:
    from task4_2_policy import Adaptive
except ModuleNotFoundError as exc:
    if exc.name!="scipy":
        raise
    Adaptive=None


class Timing(TestCase):
    def test_reference_after_cutoff(self):
        self.assertEqual(eta(2400,2,2,10),1210)
        self.assertEqual(eta(600,3,2,20),320)
        self.assertEqual(eta(9000,3,6,40),1200+(9000-1160*6)/3)
        for r in [0,-1]:
            with self.assertRaises(ValueError):
                eta(100,r,1,10)

    def test_account_for_neighbors(self):
        a=dict(s=(10000,1,1,0),r=(10000,1,1,0),p=(10000,1,1,0))
        b=dict(s=(10000,1,.5,0),r=(10000,1,2,20),p=(10000,1,.75,0))
        gain,saved,jobs=difference(a,b)
        self.assertGreater(gain,0)
        self.assertAlmostEqual(saved,260)
        self.assertEqual(jobs,dict(s=-600,r=1160,p=-300))
        self.assertIsNone(difference(a,{"s":a["s"]}))
        with self.assertRaises(ValueError):
            difference(a,dict(b,s=(1,1,1,0)))

    def test_avoid_overserving(self):
        self.assertLess(admission(2,100,2,20,1000,1),admission(1,100,1,10,1000,1))
        self.assertLess(admission(1.7,9000,2,20,1000,1),admission(1,9000,1,10,1000,1))
        self.assertGreater(admission(1.9,500,2,20,3000,1),admission(1,500,1,10,3000,1))


class Pairing(TestCase):
    def test_different_pair_sets(self):
        self.assertEqual(kinds("cross"),("htc",))
        self.assertEqual(kinds("swap"),("swap",))
        self.assertEqual(kinds("balance"),kinds("burst"))
        with self.assertRaises(KeyError):
            kinds("transfer")

    def test_swap_obeys_topology_and_availability(self):
        jobs=[Obj(uuid=g,resource_quota=Obj(gpu_type=g,gpu_num=1,locality=[1])) for g in "ab"]
        table=Obj(totals={"a":0,"b":0},by_type={"a":[1],"b":[2]},refresh=lambda:None)
        def locality(n,g):
            self.assertIn(g,table.by_type)
            return [n]
        sched=Obj(disable_htc=False,supported_gpu_types=["a","b","absent"],running_job_queue=jobs,
                  _get_best_locality=locality)
        p=Obj(arm="swap",s=sched,ri=Obj(get_crs_table=lambda:table),
              utility=lambda uid,g,n,loc: {"aa":.2,"ab":.6,"bb":.2,"ba":.1}[uid+g])
        x=Matching(p)
        x.reset()
        x.shortlist()
        self.assertEqual(x.candidate[:3],(jobs[0],jobs[1],"swap"))
        x.reset()
        table.totals["b"]=1
        x.shortlist()
        self.assertIsNone(x.candidate)

    def make_pair(self,arm):
        a=Obj(uuid="a",alias="buyer",resource_quota=Obj(gpu_type="old"))
        b=Obj(uuid="b",alias="donor")
        fork=object()
        base=Obj(fork=lambda:fork)
        def stat(uid,table,overwrite_job=None):
            return ("new" if table is fork or uid=="a" else "old",1,[1],["node"])
        sched=Obj(_get_job_rt_stat=stat,_clear_placement=lambda *args:True,_is_alloc_feasible=lambda *a:True)
        p=Obj(s=sched,stats=Counter(),e=Obj(round=5),arm=arm)
        x=Matching(p)
        x.reset()
        x.candidate=(a,b,"swap","new",1,0,base)
        return x

    def test_budget_chain_and_failure_rollback(self):
        x=self.make_pair("swap")
        x.place=Mock(side_effect=[(object(),18),None])
        self.assertIsNone(x.propose(20,8))
        self.assertEqual(x.place.call_args.args[-2:],(18,8))
        self.assertIsNone(x.proposal)
        self.assertEqual(x.moves,[])

    def test_reject_negative_seconds_even_if_progress_positive(self):
        for arm in ["swap","balance","burst"]:
            x=self.make_pair(arm)
            x.place=Mock(side_effect=[(object(),18),(object(),16)])
            with patch("task4_2_exchange.layout",return_value={}), \
                  patch("task4_2_exchange.difference",return_value=(.15,-3.,{"a":3.,"b":-6.})):
                result=x.propose(20,8)
            if arm=="swap":
                self.assertEqual(result[-1],16)
                self.assertEqual(x.proposal[1]["budget_mid"],18)
            else:
                self.assertIsNone(result)
                self.assertIsNone(x.proposal)
                self.assertEqual(x.p.stats["pair_time_rejected"],1)


@skipIf(Adaptive is None,"Requires the Arena environment")
class Policy(TestCase):
    def test_single_admission_with_restoration(self):
        opt=Adaptive.__new__(Adaptive)
        job=Obj(uuid="x",resource_quota=Obj(gpu_num=4))
        previous=job.resource_quota
        opt.arm="burst"
        opt.pressure=True
        opt.s=Obj(submit_init_job_queue=[job])
        opt.stats=Counter()
        opt.opening=Mock(return_value=("g",1,[1]))
        native=Mock(return_value=(False,None,8))
        with patch.dict(sys.modules,scheduler=Obj(ResourceQuota=lambda *a:a)):
            self.assertFalse(opt.first(native,None,job,8,3)[0])
        native.assert_called_once()
        self.assertIs(job.resource_quota,previous)
        self.assertIsNone(opt.fitting)
        self.assertEqual(opt.stats["burst_smaller"],1)
        self.assertEqual(opt.stats["burst_accepted"],0)
