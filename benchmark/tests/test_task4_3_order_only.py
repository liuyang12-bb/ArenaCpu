"""OrderOnly uses the original Priority queue hook and leaves the host executor alone."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import task4_3_order_only as diag
from task4_2_priority_check import audit_order


class OrderOnlyTest(unittest.TestCase):
    def setUp(self):
        self.nodes = {"a":("a100",8),"b":("v100",4)}
        self.rates = {"m":{"1_a100_1_n_1_d":[8,True],"1_v100_1_n_1_d":[6,True],
                           "1_a100_1_n_2_d":[80,True]}}
        host = NS(policy="share",cpu=6,ram=62.5,catalog=dict(cpu_per_gpu=[3,6],ram_gb_per_gpu=[62.5,125],
                  templates={"cpu":{"fractions":[[.25,.4],[.5,1.0]]}}))
        queue = [NS(alias=i,uuid=i,is_opportunism=i=="C",is_blocker=i in "DE") for i in "ABCDEFG"]
        self.s = NS(pending_job_queue=[j for j in queue if j.alias!="C"],decision_queue=queue,
                    _fit_new_jobs=object(),_running_jobs_upgrade_trial=object())
        self.s._pending_jobs_restart_trial = lambda arg: (arg,"".join(j.alias for j in self.s.decision_queue))
        records = {j.uuid:dict(model_key="m",template="cpu",remaining_iterations=n,batch=4,
                               k_samples_per_s=16,requested_gpus=2)
                   for j,n in zip(queue,[6,4,7,3,1,2,2])}
        self.e = NS(host=host,records=records,scheduler=self.s,round=4)

    def test_priority_and_native_boundaries(self):
        before = vars(self.s).copy()
        orig = deepcopy(self.e.records)
        arm = diag.install(self.e,self.nodes,self.rates)
        self.assertEqual([k for k in before if before[k] is not vars(self.s)[k]],[diag.RESTART])
        self.assertEqual(self.s._pending_jobs_restart_trial(12),(12,"BACEDFG"))
        self.assertEqual("".join(j.alias for j in self.s.pending_job_queue),"ABDEFG")
        self.assertEqual(self.e.records,orig)
        event, = arm.orders
        waiting = set("ABDEFG")
        seconds = {j:orig[j]["remaining_iterations"] for j in waiting}
        self.assertEqual(audit_order(event,waiting,{"C"},seconds),1)
        self.assertEqual(event["round"],4)
        event["after"] = list("BCAEDFG")
        with self.assertRaises(ValueError):
            audit_order(event,waiting,{"C"},seconds)

    def test_live_remaining_iterations_and_single_waiter(self):
        self.e.records["A"]["k_samples_per_s"] = 200
        arm = diag.install(self.e,self.nodes,self.rates)
        self.assertEqual(arm.priority(self.s.decision_queue[0]),3)
        self.e.records["A"]["remaining_iterations"] = 1
        self.assertEqual(arm.priority(self.s.decision_queue[0]),.5)
        self.s.pending_job_queue = self.s.decision_queue = self.s.decision_queue[:1]
        self.assertEqual(self.s._pending_jobs_restart_trial(3),(3,"A"))
        self.assertFalse(arm.orders)

    def test_refuses_an_active_host_policy(self):
        self.e.host.policy = "active"
        with self.assertRaisesRegex(ValueError,"host"):
            diag.install(self.e,self.nodes,self.rates)

    def test_common_denominator_and_window_weighting(self):
        def block(n):
            return np.array([[n,100,40,n-50],[n,100,40,n-50]],dtype=float)
        groups = {key:[block(a),block(b)] for key,(a,b) in
                  {"share":(1000,3000),diag.ARM:(1000,2200),"priority":(900,2100),"release":(700,2100)}.items()}
        tables = diag.tables(groups,[10,11])
        self.assertEqual(len(tables["pairs"]),12)
        first, second = tables["attribution"]
        for row in (first,second):
            self.assertAlmostEqual(row["order_only_pp"],20)
            self.assertAlmostEqual(row["order_only_pp"]+row["extra_pp"],row["full_pp"])
        self.assertAlmostEqual(first["extra_pp"],5)
        self.assertAlmostEqual(second["extra_pp"],10)
        self.assertAlmostEqual(tables["summary"][1]["gain_pct"],6.25)


if __name__=="__main__":
    unittest.main()
