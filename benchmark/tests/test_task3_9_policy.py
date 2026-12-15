"""Native constraint adapter and independent execution checks."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import task3_9_audit as audit
import task3_9_matrix as matrix
try:
    from task3_9_policy import Bridge, desired_step, increment
except ModuleNotFoundError as error:
    if error.name!="scipy":
        raise
    Bridge=None


@unittest.skipIf(Bridge is None, "Requires Arena environment with scipy")
class Policy(unittest.TestCase):
    def test_upgrade(self):
        self.assertEqual(increment(-3,True),0)
        self.assertEqual(increment(0,True),0)
        self.assertGreater(increment(.1,True),increment(100,False))
        self.assertLess(increment(.1,False),increment(.5,False))

    def test_no_overshoot(self):
        for old,new,goal,ok in [
            (("a",1),("a",2),("a",4),True),
            (("a",2),("a",4),("a",2),False),
            (("a",2),("b",2),("b",4),True),
            (("a",2),("b",2),("b",1),False),
            (("a",1),("a",2),None,False)]:
            self.assertEqual(desired_step(old,new,goal),ok)

    def test_pending_and_native_use_original_with_same_budget(self):
        b=Bridge.__new__(Bridge)
        job=SimpleNamespace(uuid=1)
        b.targets={1:("a",1)}
        for arm,submissions in (("target",[]),("native",[job])):
            b.arm=arm
            b.s=SimpleNamespace(submit_init_job_queue=submissions)
            original=Mock(return_value=(False,None,112))
            table=object()
            self.assertEqual(b.first(original,table,job,112,5),(False,None,112))
            original.assert_called_once_with(table,job,112,5)

    def test_only_log_score_charges_estimate(self):
        b=Bridge.__new__(Bridge)
        b.e=SimpleNamespace(records={1:dict(job="j",model_key="r")},tune=lambda n:10*n)
        b.values={1:(5.,100000.,1.,3.)}
        b.rates={"r":{"1_a_1_n_1_d":[10.,True]}}
        b.alloc={}
        charged=b.value(1,"a",1,[1])
        b.alloc["j"]=("a",1,("n0",),0,0)
        self.assertGreater(b.value(1,"a",1,[1]),charged)
        self.assertIsNone(b.value(1,"b",1,[1]))


class Audit(unittest.TestCase):
    def test_targets(self):
        row={"running":[dict(job="j",gpu="a",nodes=[["n",1,6,62.5]])],"pending":["p"]}
        targets={"targets":{"j":["a",1],"p":["a",1]},"hits":1}
        self.assertEqual(audit.check_targets(row,targets,{"n":("a",2)})["target_pending"],1)
        for bad in (dict(targets,hits=2),dict(targets,targets={"z":["a",2]})):
            with self.assertRaises((AssertionError,ValueError)):
                audit.check_targets(row,bad,{"n":("a",2)})

    def test_shared_and_distributed_quotas(self):
        job=dict(job="j",nodes=[["n",1,12,125],["s",1,12,125]])
        row={"running":[job]}
        nodes={"n":("a",2),"s":("a",2)}
        audit.verify_contracts(row,{},nodes,{},None)
        job["nodes"][0][2]=11
        with self.assertRaises((AssertionError,ValueError)):
            audit.verify_contracts(row,{},nodes,{},object())

    def test_disjoint_paths(self):
        self.assertEqual(len({matrix.folder(Path("base"),c) for c in matrix.CELLS}),64)
        self.assertEqual(len({matrix.source(Path("base"),c) for c in matrix.CELLS}),16)
        self.assertEqual(len(set(matrix.SEEDS)&set(range(3801,3809))),0)
