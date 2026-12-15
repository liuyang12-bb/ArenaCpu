from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import task4_3_matrix as matrix
from task4_3_audit import expected
from task4_3_policy import duration,factor


class Task43Audit(TestCase):
    def test_independent_rate_and_noise(self):
        job=dict(template="cpu",job="job_040",model_key="b",requested_gpus=2,k_samples_per_s=24)
        catalog=dict(templates={"cpu":{"fractions":[[.5]]}},cpu_per_gpu=[6])
        profile={"1_v100_1_n_1_d":[11,False],"1_a100_1_n_1_d":[3,True],"1_v100_1_n_2_d":[40,True]}
        free=dict(v100=2,a100=4,a10=3)
        value=expected(job,540,{"b":profile},catalog,free,40,4603)
        self.assertAlmostEqual(value,duration(540,11,6,profile,free,40)*factor(4603,job["job"]))
        self.assertEqual(expected(job,540,{"b":profile},catalog,{},30),90)

    def test_development_sources_are_separate(self):
        cell=matrix.Cell(30,3,6,4302,"priority")
        base=matrix.BASE/"dev"
        self.assertEqual(matrix.folder(base,cell).parent.parent,matrix.ARCH)
        self.assertEqual(matrix.folder(base,cell._replace(policy="dynamic")).parent.parent,base)
        self.assertNotEqual(matrix.folder(base,cell._replace(policy="share")).parent.parent,base)
        test=cell._replace(seed=4601)
        self.assertEqual(matrix.folder(matrix.BASE,test).parent.parent,matrix.BASE)
        self.assertEqual(matrix.folder(matrix.BASE,test._replace(policy="share")).parent.parent,
                         matrix.BASE/"holdout")

    def test_incomplete_development_blocked(self):
        plan=dict(stage="dev",seeds=list(range(4301,4305)),policies=["share","priority",*matrix.ARMS])
        with patch.object(matrix,"read_json",return_value=plan), \
                patch.object(matrix,"audit_of",return_value={"runs":19}):
            with self.assertRaises(ValueError):
                matrix.selection(Path("dev"))
