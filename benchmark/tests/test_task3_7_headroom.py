"""One-round headroom checks on small, independently solvable instances."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import task3_7_headroom as h


CATALOG = dict(cpu_per_gpu=[1, 2, 3, 4], ram_gb_per_gpu=[62.5, 125], templates={
    "cpu": {"fractions": [[x, x] for x in (.2, .5, .7, 1.)]},
    "flat": {"fractions": [[1., 1.]]*4},
    "memory": {"fractions": [[.5, 1.]]*4},
    "both": {"fractions": [[.2, .2], [.4, .4], [.5, .5], [.5, 1.]]},
})


def replay(placements, extra=None):
    """Each local job has reference speed 1/s, GPU speed 1/s and one card."""
    nodes = {n: ("a40", 2) for n in placements}
    nodes.update(extra or {})
    engine = h.Audit(CATALOG, nodes, 2, 62.5)
    records, items = {}, []
    for node, specs in placements.items():
        for name, template, work in specs:
            records[name] = dict(batch=1, template=template, requested_gpus=1,
                                 input_iter=1000, reference_seconds=1000, k_samples_per_s=1.)
            c, r = 4/len(specs), 125/len(specs)
            speed = CATALOG["templates"][template]["fractions"][int(c)-1][int(r/62.5)-1]
            items.append(dict(job=name, gpu="a40", changed=False, remaining_iterations=work,
                              nodes=[[node, 1, c, r]], gpu_samples_per_s=1., effective_samples_per_s=speed))
    return engine.inspect(dict(running=items), records)


HUNGRY = [("u", "cpu", 500), ("v", "cpu", 500)]


class Headroom(unittest.TestCase):
    def test_swap_replans_both_endpoints_and_debits_two_jobs(self):
        counts, actions = replay({"a": HUNGRY, "b": [("w", "flat", 500), ("x", "flat", 500)]})
        self.assertEqual(counts["baseline"], 900)
        self.assertEqual(counts["migrations"], 0)
        self.assertEqual(counts["swaps"], 4)
        self.assertEqual(counts["paid_affected"], 4)
        self.assertEqual(counts["cpu_imbalance"], 2)
        self.assertEqual(counts["ram_imbalance"], 0)
        self.assertAlmostEqual(counts["free"], 120)
        self.assertAlmostEqual(counts["paid"], 103)
        self.assertAlmostEqual(counts["paid_upper"], 103)
        self.assertEqual(counts["paid_harmed"], 1)
        self.assertEqual(counts["safe"], 0)
        self.assertEqual(len(actions), 1)

    def test_cap_remaining_work_prevents_spurious_harm(self):
        counts, _ = replay({"a": HUNGRY, "b": [("w", "flat", 90), ("x", "flat", 90)]})
        self.assertEqual(counts["baseline"], 480)
        self.assertAlmostEqual(counts["safe"], 113)
        self.assertEqual(counts["paid_harmed"], 0)

    def test_migration_needs_free_slots_of_the_right_gpu(self):
        counts, _ = replay({"a": HUNGRY}, extra={"b": ("v100", 16)})
        self.assertEqual(counts["migrations"], 0)
        self.assertEqual(counts["paid"], 0)
        self.assertEqual(counts["cpu_imbalance"], 0)
        counts, _ = replay({"a": HUNGRY, "b": []})
        self.assertEqual(counts["migrations"], 2)
        self.assertEqual(counts["paid_moves"], 1)
        self.assertAlmostEqual(counts["paid"], 290)
        self.assertAlmostEqual(counts["safe"], 290)
        self.assertEqual(counts["cpu_imbalance"], 2)

    def test_ram_only_and_joint_threshold(self):
        counts, _ = replay({"a": [("u", "memory", 500), ("v", "memory", 500)], "b": []})
        self.assertEqual(counts["ram_imbalance"], 2)
        self.assertAlmostEqual(counts["ram_only"], 300)
        self.assertEqual(counts["cpu_only"], 0)
        self.assertAlmostEqual(counts["pool_upper"], 300)
        counts, _ = replay({"a": [("u", "both", 500), ("v", "both", 500)]})
        self.assertEqual(counts["ram_only"], 0)
        self.assertGreater(counts["joint_ceiling"], counts["cpu_only"])
        self.assertLess(counts["pool_upper"], counts["joint_ceiling"])

    def test_all_nodes_with_distributed_peer_excluded(self):
        job = dict(batch=1, template="cpu", requested_gpus=2,
                   input_iter=1000, reference_seconds=1000, k_samples_per_s=1.)
        item = dict(job="j", gpu="a40", changed=False, remaining_iterations=500,
                    nodes=[["a", 1, 2, 62.5], ["b", 1, 4, 125]],
                    gpu_samples_per_s=1., effective_samples_per_s=.5)
        records = {"j": job, "x": dict(job, requested_gpus=1, template="flat")}
        peer = dict(item, job="x", nodes=[["a", 1, 2, 62.5]], effective_samples_per_s=1.)
        audit = h.Audit(CATALOG, {n: ("a40", 2) for n in ("a", "b", "c")}, 2, 62.5)
        counts, _ = audit.inspect(dict(running=[item, peer]), records)
        self.assertEqual(counts["baseline"], 450)
        self.assertEqual(counts["migrations"], 0)
        self.assertEqual(counts["movable_job_rounds"], 0)
        self.assertEqual(counts["local_pool_upper"], 0)
        self.assertGreater(counts["pool_upper"], 0)

    def test_existing_reconfiguration_and_extra_cost(self):
        j = h.job_state(dict(job="z", gpu="a100", gpu_samples_per_s=1, effective_samples_per_s=1,
                             nodes=[["a", 8, 16, 500]], changed=True, remaining_iterations=1000),
                        dict(batch=1, input_iter=1000, reference_seconds=1000,
                             requested_gpus=8, template="flat", k_samples_per_s=1.))
        self.assertEqual(j.base, 260)
        self.assertEqual(j.progress(1., move=True), 220)

    def test_matching_bounds_and_conflicts(self):
        edges = [h.Edge(a, b, "j", "k", 10+pay, pay, harm, 2) for a, b, pay, harm in
                 (("p", "q", 7, 1), ("q", "r", 5, 0), ("p", "s", 4, 0))]
        counts, paid = h.disjoint(edges)
        self.assertEqual(counts["safe"], 9)
        self.assertEqual(counts["paid"], 9)
        self.assertEqual(counts["paid_upper"], 11.5)
        self.assertEqual(len(paid), 2)
        self.assertEqual(len({x for e in paid for x in (e.a, e.b)}), 4)

    def test_price_relaxation_bounds_exhaustive_feasible_allocations(self):
        env = h.Envelope(CATALOG, 2, 62.5)
        planner = h.Planner(CATALOG, 2, 62.5, True)
        choices = list(product(planner.cores, planner.memory))
        for a, b in product(CATALOG["templates"], repeat=2):
            group = [h.Job("u", "a40", (2, a, .5, 1.), 280, 500, 1., 0, 0),
                     h.Job("v", "a40", (1, b, 1., 1.), 300, 175, 1.25, 0, 0)]
            for cap in (3, 4, 5, 6):
                best = max(group[0].progress(planner.rate(group[0].spec, 2*c, 2*m)) +
                           group[1].progress(planner.rate(group[1].spec, d, r))
                           for (c, m), (d, r) in product(choices, repeat=2)
                           if 2*c+d <= 2*cap and 2*m+r <= cap*62.5)
                upper = env.upper(group, cap)
                self.assertGreaterEqual(upper+1e-8, best)
                self.assertLessEqual(upper, 280 + 175/1.25 + 1e-8)

    def test_zero_work_time_has_no_undefined_percentage(self):
        counts, paid = replay({"a": []})
        self.assertEqual(paid, [])
        self.assertIsNone(h.summarize(counts)["paid_pct"])


if __name__ == "__main__":
    unittest.main()
