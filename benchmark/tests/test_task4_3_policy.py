import sys
from pathlib import Path
from unittest import TestCase

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from task4_3_policy import duration,factor


class Ranking(TestCase):
    def setUp(self):
        self.rates={"1_a100_1_n_1_d":[10,True],"1_a40_1_n_1_d":[4,True]}

    def test_unavailable_device_excluded(self):
        self.assertEqual(duration(80,10,10,self.rates,{"a10":12,"a100":4},30),8)
        with self.assertRaises(ValueError):
            duration(80,10,10,self.rates,{"a10":12},40)

    def test_busy_queue_and_types(self):
        def value(waiting,fast,slow):
            return duration(100,10,20,self.rates,{"a100":fast,"a40":slow},waiting)
        self.assertAlmostEqual(value(10,0,9),5+(10+10*25)/22)
        self.assertGreater(value(10,0,9),value(2,0,9))
        self.assertGreater(value(10,0,9),value(10,9,0))

    def test_host_limit(self):
        for wait in (2,88,218):
            self.assertAlmostEqual(duration(160,10,2,self.rates,{"a100":3,"a40":8},wait),80)

    def test_disturbance_is_job_stable(self):
        self.assertEqual(factor(4601,"job_085"),factor(4601,"job_085"))
        self.assertNotEqual(factor(4601,"job_085"),factor(4602,"job_085"))
        self.assertTrue(all(.7<=factor(4601,str(i))<=1.3 for i in range(320)))
