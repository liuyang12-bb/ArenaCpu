"""Small exactly solvable progress bounds, cost and no-harm checks for Task 3.8."""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
try:
    import task3_8_bound as b
except ModuleNotFoundError as exc:
    if exc.name != "scipy":
        raise
    raise unittest.SkipTest("Run Task 3.8 LP tests in the Arena simulation environment") from exc


HOST = dict(cpu_per_gpu=[1, 2], ram_gb_per_gpu=[62.5, 125], templates={
    "flat": dict(fractions=[[1., 1.], [1., 1.]]),
    "cpu": dict(fractions=[[.5, .5], [1., 1.]]),
    "ram": dict(fractions=[[.5, 1.], [.5, 1.]])})
A, B = "1_a_1_n_1_d", "1_b_1_n_1_d"
NODES = {"a1": ("a", 1), "b1": ("b", 1)}


def task(job, gpu, rate, template="flat", effective=None, work=1000., changed=False, direct=True):
    r = dict(batch=1, input_iter=1000, reference_seconds=1000., model_key=job, template=template,
             requested_gpus=1, k_samples_per_s=1.)
    x = dict(job=job, gpu=gpu, gpu_samples_per_s=rate, remaining_iterations=work,
             nodes=[[gpu+"1", 1, 1, 62.5]], effective_samples_per_s=rate if effective is None else effective,
             changed=changed, evidence="exact" if direct else "native_fallback")
    return x, r


def run(nodes, rates, tasks):
    model = b.Relaxation(nodes, rates, rates.keys(), HOST, 1, 62.5)
    return model.evaluate({"running": [x for x, r in tasks]}, {x["job"]: r for x, r in tasks})


class Bound38(unittest.TestCase):
    def test_oracle_filters_physical_and_unsupported_widths(self):
        rates = {"m": {A: (.4, True), B: (.6, False), "2_a_2_n_1_d": (1., True),
                       "1_a_1_n_2_d": (1., True), "1_c_1_n_1_d": (1., True)}}
        widths, slots, layouts = b.inventory(NODES, rates, ["m"])
        self.assertEqual(widths, slots)
        self.assertEqual(set(layouts["m"]), {A, B})
        rates["m"]["1_b_1_n_3_d"] = (1., True)
        with self.assertRaises(ValueError):
            b.inventory(NODES, rates, ["m"])

    def test_switch_replaces_or_adds_charge_and_retains_incumbent(self):
        data = run(NODES, {"m": {A: (.5, False), B: (1., False)}},
                   [task("m", "a", .5, changed=True, direct=False)])
        self.assertEqual(data["baseline_s"], 145)
        self.assertAlmostEqual(data["fixed_s"], 145)
        self.assertAlmostEqual(data["elastic_s"], 145)
        self.assertAlmostEqual(data["elastic_extra_s"], 135)
        self.assertAlmostEqual(data["direct_targets_s"], 0)
        self.assertAlmostEqual(data["anchor_s"], 0)

    def test_variable_width_and_compact_filter(self):
        nodes = {"a1": ("a", 2), "a2": ("a", 2)}
        data = run(nodes, {"m": {A: (1., True), "2_a_2_n_1_d": (2., True)}},
                   [task("m", "a", 1.)])
        self.assertAlmostEqual(data["fixed_s"], 0)
        self.assertAlmostEqual(data["compact_s"], 0)
        self.assertAlmostEqual(data["same_type_s"], 260)
        self.assertAlmostEqual(data["elastic_s"], 260)

    def test_cache_cannot_be_borrowed_from_unrelated_gpu(self):
        rates = {"m": {A: (1., True)}}
        m = task("m", "a", 1., "ram", .5)
        separate = run(NODES, rates, [m])
        combined = run({"a1": ("a", 2)}, rates, [m])
        self.assertAlmostEqual(separate["elastic_s"], 0)
        self.assertAlmostEqual(combined["anchor_s"], 150)

    def test_uneven_distributed_quota_retains_observed_work(self):
        nodes = {"a1": ("a", 2), "a2": ("a", 2)}
        rates = {"m": {"2_a_2_n_1_d": (2., True)}}
        item, rec = task("m", "a", 2., "cpu", 1.)
        item["nodes"] = [["a1", 1, 1, 62.5], ["a2", 1, 2, 125]]
        data = run(nodes, rates, [(item, rec)])
        self.assertAlmostEqual(data["baseline_s"], 300)
        self.assertAlmostEqual(data["anchor_s"], 300)
        self.assertAlmostEqual(data["compact_safe_s"], 300)

    def test_protecting_all_jobs_blocks_profitable_unfair_exchange(self):
        rates = {"x": {A: (.8, True), B: (.5, True)}, "y": {A: (1., True), B: (.1, True)}}
        data = run(NODES, rates, [task("x", "a", .8), task("y", "b", .1)])
        self.assertAlmostEqual(data["fixed_s"], 165)
        self.assertAlmostEqual(data["elastic_safe_s"], 0)
        self.assertAlmostEqual(data["fixed_safe_s"], 0)
        self.assertAlmostEqual(data["same_type_s"], 0)

    def test_fractional_layout_is_a_bound_and_can_beat_integral_allocation(self):
        quantities = np.array([1, 3, 1, 3])
        rates = np.array([1., 5., 1., 5.])
        upper, gap = b.dual(np.array([0, 0, 1, 1]), np.zeros(4, dtype=int),
                            np.tile(quantities[:, None], (1, 3)), rates, np.ones(2), np.full(3, 3.))
        exact = max(rates[x]+rates[y] for x, y in product(range(2), range(2, 4))
                    if quantities[x]+quantities[y] <= 3)
        self.assertAlmostEqual(upper, 4)
        self.assertEqual(exact, 2)
        self.assertLess(gap, 1e-7)
        with self.assertRaises(ValueError):
            b.dual(np.array([0]), np.array([0]), np.ones((1, 3)), np.array([1.]), np.ones(2), np.ones(3))

    def test_remaining_work_caps_candidate_payoff(self):
        data = run(NODES, {"m": {A: (.5, True), B: (1., True)}},
                   [task("m", "a", .5, work=151)])
        self.assertAlmostEqual(data["baseline_s"], 150)
        self.assertAlmostEqual(data["elastic_s"], 1)

    def test_empty_round_and_aggregate_have_no_undefined_gain(self):
        data = run(NODES, {"m": {A: (.5, True)}}, [])
        totals = b.aggregate([data])
        totals.update(exchange_s=0., old_pool_s=0.)
        self.assertEqual(totals["active"], 0)
        self.assertIsNone(b.percent(totals)["elastic_pct"])


if __name__ == "__main__":
    unittest.main()
