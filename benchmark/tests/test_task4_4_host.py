"""Exercise the exact host controls and their shared execution/audit entry points."""
from itertools import product
from math import prod
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import read_json
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
import task3_2_allocate as allocation
import task3_9_audit as audit
import task4_4_host as host


class HostControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = read_json(CATALOG)

    def test_cpu_only_matches_original_even_for_partial_occupancy(self):
        specs = ((1, "cpu_cache_sensitive", 1, 10), (2, "low_sensitivity", 1, .1))
        cpu = host.planner("no_cache", self.catalog)
        expected = allocation.Planner(self.catalog, 6, 62.5, False).solve(4, specs)
        self.assertEqual(cpu.solve(4, specs), expected)
        self.assertEqual(expected[0], (9, (4 / 3) * 62.5))
        self.assertEqual(expected[1][1], (8 / 3) * 62.5)
        self.assertEqual(host.planner("no_host", self.catalog).solve(4, specs),
                         ((8., (4 / 3) * 62.5), (16., (8 / 3) * 62.5)))

    def test_cache_only_can_reassign_with_non_default_ratio(self):
        specs = ((2, "cpu_cache_sensitive", 1, 10), (2, "low_sensitivity", 1, 10))
        policy = host.planner("no_cpu", self.catalog, 12, 93.75)
        self.assertEqual(policy.solve(4, specs), ((24., 250.), (24., 125.)))

    def test_cache_only_matches_exhaustive_search(self):
        for capacity, cpu, ram in ((4, 6, 62.5), (8, 11, 75.), (4, 12, 93.75)):
            policy = host.planner("no_cpu", self.catalog, cpu, ram)
            for family in policy.responses:
                specs = ((1, "cpu_cache_sensitive", 1, 10), (2, family, 1, .8))
                equal = host.planner("no_host", self.catalog, cpu, ram).solve(capacity, specs)
                reference = [policy.rate(s, *q) for s, q in zip(specs, equal)]
                best = prod(reference)
                for sizes in product(policy.memory, repeat=2):
                    total = [s[0] * m for s, m in zip(specs, sizes)]
                    if sum(total) > capacity * ram:
                        continue
                    speeds = [policy.rate(s, q[0], m) for s, q, m in zip(specs, equal, total)]
                    if all(x >= .8 * y - 1e-10 for x, y in zip(speeds, reference)):
                        best = max(best, prod(speeds))
                quotas = policy.solve(capacity, specs)
                self.assertEqual([c for c, _ in quotas], [c for c, _ in equal])
                self.assertLessEqual(sum(m for _, m in quotas), capacity * ram + 1e-10)
                self.assertAlmostEqual(prod(policy.rate(s, *q) for s, q in zip(specs, quotas)), best)

    def test_nominal_cache_saturates_before_cpu_fixed_jobs_can_benefit(self):
        policy = host.planner("no_cpu", self.catalog)
        for capacity in (2, 4, 8):
            for occupied in range(2, capacity + 1):
                ratio = capacity / occupied
                for template in policy.responses:
                    spec = (1, template, 1., 10.)
                    self.assertEqual(policy.rate(spec, 6 * ratio, 62.5 * ratio),
                                     policy.rate(spec, 6 * ratio, max(policy.memory)))

    def test_installation_execution_and_ledger_checks(self):
        for mode in host.MODES:
            with host.install(mode):
                model = HostModel(self.catalog, "share", 6, 62.5, "cards")
                specs = ((1, "cpu_cache_sensitive", 1., 10.), (2, "low_sensitivity", 1., .1))
                jobs, records, rates = [], {}, {}
                for j, (w, template, k, gpu) in zip("ab", specs):
                    records[j] = dict(job=j, model_key=j, template=template,
                                      requested_gpus=w, k_samples_per_s=k * w)
                    rates[j] = {f"1_g_1_n_{w}_d": (gpu, True)}
                    jobs.append(Obj(uuid=j, alias=j, model_name=j, batch_size=1,
                                    resource_quota=Obj(gpu_type="g"),
                                    resource_alloc=Obj(node_to_gpu_table={1: list(range(w))})))
                engine = Obj(host=model, capacity={1: (4, "N")}, records=records,
                             scheduler=Obj(running_job_queue=jobs),
                             gpu_time=lambda j, *_: .1 if j == "a" else 10.)
                active = allocation.ActiveHosts(engine, True)
                active.allocate()
                self.assertEqual(active.planner.mode, mode)
                self.assertEqual(bool(active.contracts), mode == "no_cache")
                expected = active.planner.solve(4, specs)
                events = []
                for j, spec, quota in zip("ab", specs, expected):
                    placement = [("N", spec[0], *model.node_share(4, 3, spec[0]))]
                    model.limit(records[j], placement)
                    self.assertEqual(placement[0][2:], quota)
                    events.append(dict(job=j, nodes=placement))
                verifier = audit.Planner(self.catalog, 6, 62.5, True)
                audit.verify_contracts(dict(running=events), records, {"N": ("g", 4)}, rates, verifier)
                events[0]["nodes"][0] = ("N", 1, 999., 999.)
                with self.assertRaises(ValueError):
                    audit.verify_contracts(dict(running=events), records, {"N": ("g", 4)}, rates, verifier)
            self.assertIs(allocation.Planner, host.Planner)
            self.assertIs(audit.Planner, host.Planner)

    def test_reject_bad_mode_or_overfull_node(self):
        with self.assertRaises(ValueError):
            host.install("no_service")
        for mode in host.MODES:
            with self.assertRaises(ValueError):
                host.planner(mode, self.catalog).solve(1, ((2, "low_sensitivity", 1., 1.),))


if __name__ == "__main__":
    unittest.main()
