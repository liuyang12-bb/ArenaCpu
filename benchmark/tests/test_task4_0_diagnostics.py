import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from task4_0_diagnostics import effect,size


class DiagnosticTests(unittest.TestCase):
    def test_paired_gain_uses_all_jobs(self):
        result=effect([(10,20),(40,40),(5,5),(5,10)])
        self.assertAlmostEqual(result["gain_pct"],20.)
        self.assertEqual(result["wins"],2)
        self.assertLessEqual(result["lo95"],result["gain_pct"])
        self.assertGreaterEqual(result["hi95"],result["gain_pct"])

    def test_no_artificial_effect(self):
        result=effect([(1,1),(50,50),(200,200),(4,4)])
        self.assertEqual(result,dict(gain_pct=0.,lo95=0.,hi95=0.,wins=0))

    def test_size_ignores_assignment_and_outcome(self):
        rates={"m":{"1_a_1_n_1_d":[3,1],"1_b_1_n_1_d":[4,1],"1_c_1_n_2_d":[20,1]}}
        catalog=dict(cpu_per_gpu=[3,6],templates={"x":{"fractions":[[.1],[.5]]}})
        job=dict(model_key="m",input_iter=100,batch=4,requested_gpus=2,k_samples_per_s=8,template="x")
        self.assertEqual(size(job,rates,catalog),200)
        self.assertEqual(size(dict(job,jct_s=111,remaining_iterations=0),rates,catalog),200)
        self.assertEqual(size(dict(job,k_samples_per_s=100),rates,catalog),100)
