"""Behavioral tests for the active Task 3.4 policy, including native rollback."""
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_4_policy import Monitor, bonus, estimate, paths, releases


class Quota:
    def __init__(self, uid, n, gpu):
        self.gpu_num, self.gpu_type = n, gpu


class TimelineTests(unittest.TestCase):
    def test_competing_jobs_raise_restoration_threshold(self):
        self.assertEqual(releases(0, 4, 12, [(2100, 4, 8), (300, 4, 4)], 300), (300, 2100))
        self.assertEqual(releases(4, 4, 0, [(300, 4, 0)], 300), (300, 600))
        self.assertIsNone(releases(0, 8, 0, [(900, 4, 0)], 300))

    def test_no_charge_after_completion_and_no_forced_switch(self):
        done = paths(100, 10, 5, 300, 900, 20, 40)
        self.assertEqual(done["shrink_finish_s"], 40)
        self.assertEqual(done["early_samples"], 100)
        almost = paths(1410, 10, 5, 300, 300, 20, 40)
        self.assertEqual(almost["shrink_finish_s"], 302)
        switched = paths(10000, 10, 5, 300, 900, 20, 40)
        self.assertEqual(switched["shrink_finish_s"], 1500)
        self.assertEqual(switched["wait_finish_s"], 1340)
        with self.assertRaises(ValueError):
            paths(1, 10, 0, 300, 400, 20, 40)

    def test_bounded_credit(self):
        self.assertEqual(bonus(20, 10, 5, 9, 30, 50), 20)
        self.assertEqual(bonus(80, 10, 5, 9, 30, 10), 10)
        self.assertEqual(bonus(80, 10, 5, 9, 30, -1), 0)
        self.assertEqual(bonus(80, 10, 5, 5, 30, 50), 0)
        self.assertEqual(bonus(80, 10, 10, 12, 30, 50), 0)

    def test_forecast_does_not_read_other_records(self):
        class Records(dict):
            def __getitem__(self, key):
                if key == "future":
                    raise AssertionError("Future job accessed")
                return super().__getitem__(key)

            def __iter__(self):
                raise AssertionError("Full trace iterated")
            values = items = __iter__

        e = NS(interval=300, capacity={"a": (8, "node1")}, tune=lambda n: min(40, 10*n),
               records=Records(new=dict(requested_gpus=8, batch=16, remaining_iterations=1000),
                               visible=dict(requested_gpus=4, remaining_iterations=300,
                                            rate_iterations_per_s=1, debt_s=40), future=None))
        s = NS(pending_job_queue=[], running_job_queue=[NS(uuid="visible", resource_quota=Quota(0, 4, "a10"))])
        plan = dict(tune_s=40, rate=20)
        result = estimate(NS(engine=e, sched=s), "new", plan, 40)
        self.assertEqual((result["wait_s"], result["restore_s"]), (600, 900))

    def test_credit_is_settled_once_and_discarded_on_completion(self):
        rec = dict(remaining_iterations=5000, batch=2)
        def update():
            rec["remaining_iterations"] = max(0, rec["remaining_iterations"] - 1000)
        c = NS(engine=NS(records={"x": rec}, interval=300, update=update), sched=NS())
        m = Monitor(c, "recover", StringIO())
        m.targets["x"], m.credit["x"] = 10, 0
        m.account()
        c.engine.update()
        self.assertEqual(m.credit["x"], 100)
        c.sched._update_and_check_end()
        self.assertEqual(m.credit["x"], 200)
        for _ in range(3):
            c.engine.update()
        self.assertFalse(m.credit)
        self.assertFalse(m.targets)


class RetryTests(unittest.TestCase):
    def replay(self, name, restart=False, aged=False):
        original = Quota("id", 8, "a10")
        job = NS(uuid="id", resource_quota=original, alias="job", batch_size=8, model_name="m")
        base, child = NS(), NS()
        base.fork = lambda: child
        def fit(table, job, g, l):
            return (False, base, g) if table is base else (True, child, g - 1)
        s = NS(_fit_one_job=fit, pending_job_queue=[job] if restart else [], disable_scaling=False,
               _get_job_rt_stat=lambda *a, **kw: ("a10", 4, [4], ["n"]),
               _is_alloc_feasible=lambda *a: True)
        rec = dict(requested_gpus=8, input_iter=1000, batch=8, reference_seconds=800,
                   remaining_iterations=1000, arrive_round=4, reference_device_key="x", job="job")
        e = NS(records={"id": rec}, round=5 if aged else 4, gpu_time=lambda *a: 1, scheduler=s)
        c = NS(engine=e, sched=s, stats=dict, model={}, host=NS(cpu=6, ram=62.5, limit=lambda *a: 10))
        log, admissions = StringIO(), StringIO()
        monitor = Monitor(c, name, log)
        monitor.observe_retry(admissions)
        with patch("task3_4_policy.placement", return_value={"rate": 3}), patch(
                "task3_4_policy.estimate", return_value={"shrink_finish_s": 2000, "wait_finish_s": 1000}) as pred:
            result = s._fit_one_job(base, job, 7, 2)
            self.assertEqual(pred.call_count, int(not restart))
        self.assertIs(original, job.resource_quota)
        self.assertEqual(bool(admissions.getvalue()), result[0])
        self.assertEqual(bool(monitor.targets), result[0])
        self.assertEqual(json.loads(log.getvalue().splitlines()[-1])["accepted"], result[0])
        self.assertIs(result[1], child if result[0] else base)
        return result[0], result[2]

    def test_veto_keeps_original_table_and_budget(self):
        self.assertEqual(self.replay("combined"), (False, 7))
        self.assertEqual(self.replay("admit"), (False, 7))

    def test_control_and_restart_bypass(self):
        self.assertEqual(self.replay("joint_retry"), (True, 6))
        self.assertEqual(self.replay("recover"), (True, 6))
        self.assertEqual(self.replay("combined", restart=True), (True, 6))
        self.assertEqual(self.replay("admit", aged=True), (True, 6))


if __name__ == "__main__":
    unittest.main()
