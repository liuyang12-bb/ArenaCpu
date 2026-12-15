"""Exercise a native-shaped restart with real indexed slots and full host preview."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from task3_0_fast import IndexedCRS
import task4_3_release as release


def quota(uid,n,g,loc):
    return Obj(gpu_type=g,gpu_num=n,locality=loc)


def job(uid,n,g):
    return Obj(uuid=uid,alias=uid,resource_quota=quota(uid,n,g,[n]),is_opportunism=False)


class Restart:
    """A100 and V100 fully occupied. Native can either fail or split the V100."""
    def __init__(self, competing=False):
        self.a,self.b,self.j = job("a",2,"a100"),job("b",2,"v100"),job("j",1,"v100")
        self.jobs = {k:dict(arrive_round=0) for k in "abj"}
        self.nodes = {"N1":("a100",2),"N2":("v100",2)}
        self.before = {"N1":["a","a"],"N2":["b","b"]}
        self.base = IndexedCRS({node:{i:dict(type=self.nodes[node][0],status="USED",used_job_id=uid)
                                     for i,uid in enumerate(slots)} for node,slots in self.before.items()})
        self.commits, self.searches, self.quotas = [], [], []
        self.ri = Obj(node_pool={n:Obj(gpu_type=g) for n,(g,_) in self.nodes.items()},
                      get_crs_table=self.base.fork,apply_sched=self.commits.append)
        self.s = Obj(disable_scaling=False,disable_htc=False,running_job_queue=[self.a,self.b],
                     pending_job_queue=[self.j],_pending_jobs_restart_trial=self.restart,
                     _get_best_locality=lambda n,g:[n],_is_alloc_feasible=lambda *args:True,
                     _migration_search=self.search,_get_job_rt_stat=self.stat,
                     _update_crs_table_after_job_shrink=self.shrink,_fit_one_job=self.fit)
        self.competing = competing
        records = {k:dict(job=k,template="low",model_key=k,k_samples_per_s=100,requested_gpus=1)
                   for k in "abj"}
        rates = {k:{f"1_{g}_1_n_{w}_d":(30 if k=="j" and g=="v100" else 100,)
                    for g in ("a100","v100") for w in (1,2)} for k in records}
        engine = Obj(round=2,records=records,tune=lambda n:10*n,capacity={n:(2,n) for n in self.nodes},
                     host=Obj(node_share=lambda cap,used,w:(6*w,62.5*w)))
        self.p = Obj(s=self.s,e=engine,ri=self.ri,stats=Counter(),rates=rates,
                     utility=lambda uid,g,n,loc:0.2 if g=="a100" else 0.04,
                     values={uid:(100,100000,1,100) for uid in records},
                     prior_slots={n:dict(enumerate(v)) for n,v in self.before.items()},
                     host=Obj(planner=Obj(solve=self.solve)),predictor=Obj(limit=lambda rec,alloc:100))
        self.action = release.Release(self.p)

    def solve(self,cap,specs):
        self.quotas.append(specs)
        return [(6,62.5)]*len(specs)

    def stat(self,uid,table,overwrite_job=None):
        ns = table.locations(uid)
        widths = [table.counts[n][uid] for n in ns]
        return self.nodes[ns[0]][0],sum(widths),widths,ns

    def shrink(self,table,nodes,loc,uid,n):
        table[nodes[0]][1]["used_job_id"] = ""
        table[nodes[0]][1]["status"] = "IDLE"

    def search(self,target,table,g,l,is_clear_target_job_placement):
        self.searches.append((target.resource_quota.gpu_type,g,l,is_clear_target_job_placement))
        table["N1"][1]["used_job_id"] = "j"
        table["N1"][1]["status"] = "USED"
        return True,False,1,False,g-1,table

    def fit(self,table,job,g,l):
        if not self.competing:
            return False,None,g
        candidate = table.fork()
        candidate["N2"][1]["used_job_id"] = "j"
        return True,candidate,g-2

    def restart(self,limit):
        result = self.s._fit_one_job(self.base.fork(),self.j,4096,256)
        if result[0]:
            self.ri.apply_sched(result[1])
        return result

    def run(self):
        fake = Obj(MAX_RESTART_TRIAL_NUM=100,ResourceQuota=quota,deepcopy_pickle=deepcopy)
        with patch.dict(sys.modules,scheduler=fake):
            self.action.install()
            return self.s._pending_jobs_restart_trial()

    def audit(self,**changes):
        d = dict(round=2,limits=release.LIMITS,before=self.before,after={"N1":["a","j"],"N2":["b","b"]},
                 phases=[dict(name=release.RESTART,counts=dict(searches=2,commits=1,resets=1,
                             peak_iterations=2,peak_pass_debit=2))])
        move = dict(self.action.moves[0],**changes)
        return release.verify([move],self.p.stats,iter([d]),self.jobs,self.nodes)


class ReleaseTests(unittest.TestCase):
    def test_fallback_single_search_and_queue_commit(self):
        f = Restart()
        ok,table,remain = f.run()
        self.assertTrue(ok)
        self.assertEqual(remain,4095)
        self.assertEqual(f.searches,[("a100",4096,256,True)])
        self.assertEqual(len(f.commits),1)
        self.assertIs(f.commits[0],table)
        self.assertEqual(f.base.locations("j"),())
        self.assertEqual(f.j.resource_quota.gpu_type,"v100")
        self.assertEqual(f.s._fit_one_job,f.fit)
        self.assertEqual(len(f.quotas),1)
        move = f.action.moves[0]
        self.assertEqual(move["receiver_saved_s"],300)
        self.assertAlmostEqual(move["gain"],290*100/(100000+300*100))
        self.assertEqual(f.audit()["release_fallback"],1)

    def test_competes_against_original_not_idle(self):
        f = Restart(True)
        self.assertTrue(f.run()[0])
        self.assertEqual(len(f.quotas),2)
        self.assertEqual(f.audit()["release_replace"],1)
        self.assertAlmostEqual(f.action.moves[0]["gain"],290*(100-30)/(100000+300*100))

    def test_negative_saving_returns_original_and_charges_only_its_budget(self):
        f = Restart(True)
        with patch.object(release,"compare",return_value=(1.,-1.,{})):
            ok,table,remain = f.run()
        self.assertTrue(ok)
        self.assertEqual(table.locations("j"),("N2",))
        self.assertEqual(remain,4094)
        self.assertEqual(f.p.stats["release_time_rejected"],1)
        self.assertFalse(f.action.moves)

    def test_opportunistic_conflict_or_unmodified_fit_does_not_compete(self):
        for mode in ("preempt","no_change"):
            f = Restart(True)
            if mode=="preempt":
                f.b.is_opportunism = True
            else:
                f.b.resource_quota = quota("b",1,"v100",[1])
            f.run()
            self.assertFalse(f.searches)
            self.assertFalse(f.action.moves)

    def test_depth_prior_owner_and_infeasibility(self):
        for mode in ("depth","owner","infeasible"):
            f = Restart()
            if mode=="depth":
                f.j.resource_quota = quota("j",16,"v100",[8,8])
            elif mode=="owner":
                f.p.prior_slots["N1"][0] = "j"
            else:
                f.s._is_alloc_feasible = lambda *args:False
            self.assertFalse(f.run()[0])
            self.assertFalse(f.searches or f.action.moves)
        self.assertEqual(release.depth(4,1,True),4)
        self.assertEqual(release.depth(4,1,False),3)

    def test_bad_audit_fields_and_counters_fail_closed(self):
        f = Restart()
        f.run()
        for k,bad in (("round",1),("donor","j"),("receiver","b"),("budget_after",0),
                      ("gpu","h100"),("width",2),("step",2),("idle",1),("depth",1),
                      ("gain",float("nan")),("saved_s",0.),("others_saved_s",5.),("native_changes",1)):
            with self.subTest(field=k),self.assertRaises(ValueError):
                f.audit(**{k:bad})
        f.p.stats["release_trials"] += 1
        with self.assertRaises(ValueError):
            f.audit()

    def test_reject_exit_with_uncommitted_replacement(self):
        f = Restart()
        f.s._pending_jobs_restart_trial = lambda cap:f.s._fit_one_job(f.base.fork(),f.j,4096,256)
        with self.assertRaisesRegex(ValueError,"Missing release commit"):
            f.run()
        self.assertFalse(f.action.moves)
        self.assertEqual(f.s._fit_one_job,f.fit)


if __name__=="__main__":
    unittest.main()
