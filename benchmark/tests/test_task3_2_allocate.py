"""Small exact and failure-path tests for the allocation and queue interventions."""
from io import StringIO
from itertools import product
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import read_json
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_2_allocate import ActiveHosts, FLOOR, Planner
from task3_2_run import protect_pending
from task3_2_retry import install_retry
from task3_2_matrix import dirname, matrix


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = read_json(CATALOG)

    def test_memory_experiment(self):
        pair = ((2, "cpu_cache_sensitive", 1, 10), (2, "low_sensitivity", 1, 10))
        active = Planner(self.table, 12, 93.75, True)
        cpu = Planner(self.table, 12, 93.75, False)
        choice, control = active.solve(4, pair), cpu.solve(4, pair)
        self.assertEqual(control, ((24., 187.5), (24., 187.5)))
        self.assertEqual(choice[0], (24, 250.))
        self.assertEqual(choice[1][1], 125.)
        self.assertGreater(active.rate(pair[0], *choice[0]), cpu.rate(pair[0], *control[0]))

    def test_release_only_when_someone_can_use_it(self):
        p = Planner(self.table, 3, 62.5, True)
        a = (2, "cpu_sensitive", 1, 10)
        capped = (2, "low_sensitivity", 1, .4)
        self.assertEqual(p.solve(4, (a, capped)), ((10, 125.), (2, 125.)))
        self.assertEqual(p.solve(4, (capped, capped)), ((6., 125.), (6., 125.)))
        self.assertEqual(p.solve(4, (a,)), ((12., 250.),))
        with self.assertRaises(ValueError):
            p.solve(2, (a, a))

    def test_matches_exhaustive_two_dimensional_search(self):
        for c, m in ((3, 62.5), (6, 62.5), (12, 93.75)):
            p = Planner(self.table, c, m, True)
            for family in p.responses:
                specs = ((1, family, 1., 1.2), (1, "cpu_cache_sensitive", 1., .9),
                         (2, "low_sensitivity", .7, 1.3))
                best = p.solve(4, specs)
                control = [p.rate(s, s[0]*c, s[0]*m) for s in specs]
                choices = []
                for i, s in enumerate(specs):
                    opts = []
                    for cores, gb in product(p.cores, p.memory):
                        amounts = cores*s[0], gb*s[0]
                        speed = p.rate(s, *amounts)
                        if speed >= FLOOR * control[i] - 1e-10:
                            opts.append((*amounts, speed))
                    choices.append(opts)
                oracle = max(prod(v for _, _, v in plan) for plan in product(*choices)
                             if sum(x[0] for x in plan) <= c*4 and sum(x[1] for x in plan) <= m*4)
                actual = [p.rate(s, *quota) for s, quota in zip(specs, best)]
                self.assertAlmostEqual(prod(actual), oracle)
                self.assertTrue(all(v >= FLOOR*b - 1e-10 for v, b in zip(actual, control)))
                self.assertLessEqual(sum(x[0] for x in best), c*4)
                self.assertLessEqual(sum(x[1] for x in best), m*4)

    def test_hold_or_recompute_quotas(self):
        host = HostModel(self.table, "share", 3, 62.5, "cards")
        records = {name: dict(job=name, requested_gpus=2, k_samples_per_s=2.,
                              template="cpu_sensitive" if name == "a" else "low_sensitivity")
                   for name in ("a", "b")}
        jobs = [NS(uuid=n, alias=n, model_name=n, batch_size=1,
                   resource_alloc=NS(node_to_gpu_table={1: [0, 1]}),
                   resource_quota=NS(gpu_type="v100")) for n in records]
        engine = NS(host=host, capacity={1: (4, "n")}, scheduler=NS(running_job_queue=jobs),
                    records=records, gpu_time=lambda n, *_: .1 if n == "a" else 2.5)
        active = ActiveHosts(engine, True)
        active.allocate()
        slots = [("n", 2, 6., 125.)]
        self.assertAlmostEqual(host.limit(records["a"], slots), 2.*.6375)
        self.assertEqual(slots, [("n", 2, 10, 125.)])
        with self.assertRaises(ValueError):
            host.limit(records["a"], [("wrong", 2, 6., 125.)])
        jobs[1].resource_alloc.node_to_gpu_table[2] = [2, 3]
        active.allocate()
        self.assertFalse(active.contracts)
        jobs.pop()
        active.allocate()
        self.assertFalse(active.contracts)


class QueueTests(unittest.TestCase):
    def test_headroom_only_blocks_growth_below_limit(self):
        from task3_2_reserve import reserve_growth
        table = NS(refresh=lambda: None, totals={"a100": 8, "v100": 12})
        s = NS(disable_scaling=False)
        s._job_upgrade_search = lambda *_: s.disable_scaling
        controller = NS(ri=NS(get_crs_table=lambda: table), base=None, sched=s, stats=dict)
        reserve_growth(controller)
        job = NS(resource_quota=NS(gpu_num=4))
        self.assertFalse(s._job_upgrade_search(job, 8, 1))
        job.resource_quota.gpu_num = 8
        self.assertTrue(s._job_upgrade_search(job, 8, 1))
        self.assertFalse(s.disable_scaling)
        s.disable_scaling = True
        self.assertTrue(s._job_upgrade_search(job, 8, 1))
        self.assertTrue(s.disable_scaling)
        self.assertEqual(controller.stats()["reserve"], {"cards": 16, "protected_searches": 1})

    def test_no_growth_only_while_waiting(self):
        for previous in (True, False):
            s = NS(pending_job_queue=[], disable_scaling=previous)
            s._running_jobs_upgrade_trial = lambda: s.disable_scaling
            from collections import Counter
            counts = Counter()
            protect_pending(s, counts)
            self.assertEqual(s._running_jobs_upgrade_trial(), previous)
            s.pending_job_queue.append(1)
            self.assertTrue(s._running_jobs_upgrade_trial())
            self.assertEqual(s.disable_scaling, previous)
            self.assertEqual(counts["protected_trials"], 1)

    def test_guard_restored_on_exception(self):
        s = NS(pending_job_queue=[1], disable_scaling=False,
               _running_jobs_upgrade_trial=Mock(side_effect=RuntimeError))
        protect_pending(s, {"protected_trials": 0})
        with self.assertRaises(RuntimeError):
            s._running_jobs_upgrade_trial()
        self.assertFalse(s.disable_scaling)

    def test_fit_retry_restores_original_and_checks_eligibility(self):
        class Quota:
            def __init__(self, uid, count, kind):
                self.gpu_num, self.gpu_type = count, kind
        orig = Quota(1, 8, "a100")
        job = NS(resource_quota=orig, uuid=1, model_name="m", alias="j", batch_size=4)
        fail = (False, None, 5)
        good = (True, "allocation", 4)
        for result in ("success", "infeasible", "exception", "original"):
            test = Mock(side_effect=[good] if result == "original" else
                        [fail, RuntimeError() if result == "exception" else good])
            s = NS(_fit_one_job=test, pending_job_queue=[], disable_scaling=False,
                   _is_alloc_feasible=lambda *_: result != "infeasible",
                   _get_job_rt_stat=lambda *a, **kw: ("a100", 4, [4], ["n"]))
            engine = NS(scheduler=s, round=3, records={1: {"requested_gpus": 8}}, gpu_time=lambda *_: 1.)
            ctrl = NS(stats=lambda: {})
            stream = StringIO()
            install_retry(engine, ctrl, stream)
            if result == "exception":
                with self.assertRaises(RuntimeError):
                    s._fit_one_job(Mock(), job, 5, 1)
            else:
                self.assertEqual(s._fit_one_job(Mock(), job, 5, 1), fail if result == "infeasible" else good)
            self.assertIs(job.resource_quota, orig)
            self.assertEqual(test.call_count, 1 if result == "original" else 2)
            self.assertEqual(bool(stream.getvalue()), result == "success")

    def test_matrix_has_matching_budgets(self):
        self.assertEqual(len(set(map(dirname, matrix()))), 32)
        for cpu in (3, 6):
            for label in (2901, 2902, 2903):
                variants = {s for c, seed, s, m in matrix() if (c, seed, m) == (cpu, label, 62.5)}
                self.assertTrue({"joint", "joint_queue", "retry_only", "joint_retry"} <= variants)
        targets = {s for c, seed, s, m in matrix() if m == 93.75}
        self.assertEqual(targets, {"joint", "cpu_only", "host_rank"})
