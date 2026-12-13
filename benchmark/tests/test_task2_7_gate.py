"""Verify CPU accounting and capacity assumptions without running a scheduler."""
import unittest

from tools.task2_7_demand import Totals, interpolate, slowdown, split_weights


class DemandAccountingTests(unittest.TestCase):
    def test_split_conserves_each_job_aggregate_no_rank_inference(self):
        p = {"node_08": 4, "node_12": 4}
        a = split_weights(p, "A_independent")
        b = split_weights(p, "B_node_shared")
        c = split_weights(p, "C_centralized")
        self.assertEqual(a, b)
        self.assertEqual(list(c.values()), [1., 0.])
        for weight in (a, b, c):
            self.assertAlmostEqual(sum(weight.values()),1.)
            self.assertAlmostEqual(sum(120 * f for f in weight.values()),120.)

    def test_proportional_share_and_interpolation_are_separate_models(self):
        # 80 req/s per host; after 70% target and supply proportional clipping, use 1.5 cores.
        p = {"cost":.0175, "curve":[(1,44), (2,76), (4,200)]}
        linear, curve, status = slowdown(160, {"a":.5,"b":.5}, {"a":.75,"b":1}, p, .7)
        self.assertAlmostEqual(linear,.25)
        self.assertAlmostEqual(curve,.25)
        self.assertEqual(status,"within_measured_core_range")
        self.assertEqual(interpolate(p["curve"],1.5),(60.0,"interpolation"))
        self.assertEqual(interpolate(p["curve"],.75),(None,"extrapolation"))
        self.assertEqual(slowdown(160,{"a":1.0,"b":0.0},{"a":.1,"b":1.0},p,.7),(0.9,None,"extrapolation_below"))
        self.assertEqual(slowdown(1000,{"a":.98,"b":.02},{"a":1.0,"b":1.0},p,.7),
                         (0.0,None,"extrapolation_above_and_below"))

    def test_node_round_denominators_include_inactive_separately(self):
        met = Totals()
        met.put(0.,False)
        met.put(1.5,True)
        met.put(.2,True)
        report = met.export()
        self.assertAlmostEqual(report["ratio_all"],1/3)
        self.assertAlmostEqual(report["ratio_active"],1/2)
        self.assertAlmostEqual(report["mean_severity_when_overloaded"],.5)


if __name__ == "__main__":
    unittest.main()
