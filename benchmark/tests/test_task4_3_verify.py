"""Checks on the independent Task 4.3 verifier, without real experiment outputs."""
from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import task4_3_verify as v


def slots():
    jobs = [dict(job=j,arrive_round=0,jct_s=t,queue_s=q,completion_time_s=300+t,
                 start_time_s=300+q,changes=1) for j,t,q in (("a",1200,0),("b",900,300),("z",300,0))]
    frames = [["","",""],["a","a","z"],["a","b",""],["a","",""],["","",""]]
    decisions = []
    for i,clock in enumerate((0,1,3,4)):
        phase = Counter(resets=1,searches=2,commits=1) if i==1 else Counter()
        decisions.append(dict(round=clock,limits=v.LIMITS,before={"N":frames[i]},after={"N":frames[i+1]},
                              phases=[dict(name=v.RESTART,counts=phase)] if i else [],
                              changed=[["a","z"],["b"],[],[]][i]))
    move = dict(round=1,step=1,donor="a",receiver="b",request=1,cards=1,width=1,idle=0,depth=1,
                source_gpu="a100",gpu="a100",budget_before=4096,budget_after=4096,local_budget=256,
                kind="fallback",native_changes=0,gain=.01,saved_s=200,receiver_saved_s=300,
                donor_saved_s=-80,others_saved_s=-20)
    bridge = dict(events=dict(release_commits=1,release_fallback=1,release_trials=1,release_cards=1),
                  releases=[move])
    return decisions,jobs,{"N":("a100",3)},bridge


class IndependentChecks(unittest.TestCase):
    def test_clock_origin_and_work(self):
        src = dict(job_id="a",submission_time="300",batch_size="256",model_name="moe__690M",
                   gpu_type="a40",num_gpu="4",num_iteration="500")
        job = dict(job="job_001",template="low",model_key="moe_690M_256",batch=256,input_iter=100,
                   requested_gpus=4,reference_device_key="2_a40_2_n_2_d",arrive_round=0,
                   remaining_iterations=0,debt_s=0,start_time_s=600,completion_time_s=900,jct_s=600,queue_s=300)
        args = ([src],{"a":"low"},[job],{"N":("a40",2)},1)
        self.assertEqual(v.source_jobs(*args),300)
        for k,bad in (("jct_s",-10000),("input_iter",99),("reference_device_key","1_a40_1_n_4_d")):
            with patch.dict(job,{k:bad}),self.assertRaises(ValueError):
                v.source_jobs(*args)
        src["submission_time"]="0"
        with self.assertRaisesRegex(ValueError,"wall time"):
            v.source_jobs(*args)

    def test_integrates_quiet_time_and_separates_net_changes(self):
        cnt = v.physical(*slots(),True)
        self.assertEqual(cnt["slot_gpu_rounds"],8)
        self.assertEqual(cnt["slot_charge_s"],40)
        self.assertEqual(cnt["slot_reconfig_s"],0)
        self.assertEqual(cnt["donor_net_halved"],1)
        self.assertEqual(cnt["release_fallback"],1)
        self.assertEqual(cnt["restart_searches"],2)

    def test_rejects_missing_native_search_or_false_recovery(self):
        for k,bad in (("native_changes",1),("receiver","z"),("depth",2),("others_saved_s",0),
                      ("step",2),("budget_after",4095),("receiver_saved_s",10)):
            d,j,n,b = slots()
            b["releases"][0][k]=bad
            with self.subTest(field=k),self.assertRaises(ValueError):
                v.physical(d,j,n,b,True)
        d,j,n,b = slots()
        d[1]["phases"][0]["counts"]["searches"]=1
        with self.assertRaises(ValueError):
            v.physical(d,j,n,b,True)
        with self.assertRaises(ValueError):
            v.physical(*slots(),False)

    def test_missing_or_changed_slot_and_ledger(self):
        d,j,n,b = slots()
        with self.assertRaises(ValueError):
            v.physical(d[:-1],j,n,b,True)
        j[1]["queue_s"] = 0
        with self.assertRaises(ValueError):
            v.physical(d,j,n,b,True)
        j[1]["queue_s"] = 300
        d[1]["changed"] = ["a","b"]
        with self.assertRaises(ValueError):
            v.physical(d,j,n,b,True)

    def test_uses_pooled_total_and_strict_threshold(self):
        old = [dict(job="a",jct_s=300,queue_s=0),dict(job="b",jct_s=1200,queue_s=0)]
        new = [old[0],dict(job="b",jct_s=900,queue_s=0)]
        with patch.object(v,"check"):
            actual = v.contrast({},new,old)
        self.assertEqual(actual["gain_pct"],20.)
        self.assertFalse(actual["over20"])
        self.assertEqual(actual["p95_jct_s"],900)
        self.assertIsNone(actual["mean_queue_gain_pct"])
        self.assertEqual(v.contrast(actual,new,old),actual)
        with self.assertRaises(ValueError):
            v.contrast(dict(actual,over20=True),new,old)
        with self.assertRaises(ValueError):
            v.contrast(actual,new,old[::-1])

    def test_dev_ignores_controls_and_resolves_ties_in_locked_order(self):
        dev = dict(jobs_per_policy=1280,freeze_sha256="f",audit_sha256="a",
                   policies={p:dict(total_jct_s=t) for p,t in
                             zip(("share","priority","joint","dynamic","release"),(100,100,800,900,800))})
        self.assertEqual(v.selected(dev)["winner"],"release")
        dev["policies"]["dynamic"]["total_jct_s"] = 800
        self.assertEqual(v.selected(dev)["winner"],"dynamic")

    def test_leave_one_window_out_recomputes_the_ratio(self):
        windows = [dict(total=a,control_total=b,gain_pct=100*(b-a)/b)
                   for a,b in ((300,300),(300,600),(2400,3000))]
        result = v.robustness(windows)
        self.assertEqual(result["median_window_gain_pct"],20)
        self.assertAlmostEqual(result["loo_min_mean_jct_gain_pct"],100*600/3300)
        self.assertAlmostEqual(result["loo_max_mean_jct_gain_pct"],100/3)

    def test_whole_window_resampling_nearest_rank(self):
        blocks = [[dict(jct_s=x,queue_s=0)]*20 for x in (300,900)]
        state = v.resample(blocks,v.draws(2))
        self.assertEqual(set(state["mean_jct"]),{300,600,900})
        self.assertEqual(set(state["p95_jct"]),{300,900})
        with patch.object(v,"check") as checked:
            v.intervals({f"over{i}":"False" for i in v.TARGETS},state,state)
        by_key = {call.args[1]:call.args[2] for call in checked.call_args_list}
        self.assertEqual(by_key["mean_jct_gain_pct_lo95"],0)
        self.assertEqual(by_key["p95_jct_saved_s_hi95"],0)
        self.assertIsNone(by_key["mean_queue_gain_pct_lo95"])


if __name__=="__main__":
    unittest.main()
