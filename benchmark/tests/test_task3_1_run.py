"""Regression checks for the shared runner, the threshold ablation and the job ledger."""
from types import SimpleNamespace as NS
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_1_policy as scorer
from task3_1_run import quiet_round, step_without_decision
from task3_1_rank import allow_nonpositive
from task3_1_audit import audit_rows
from task3_1_matrix import matrix
from task3_1_chains import adjacent


class TestExecution(unittest.TestCase):
    def setUp(self):
        s = NS(submit_init_job_queue=[], ended_job_queue=[], in_profile_job_queue=[],
               enable_ddl=False, prepend_profile_overhead=False, resched_time_debt_table={},
               running_job_queue=[NS(uuid=1)], _update_timer=Mock(),
               _update_queue_time_table=Mock(), _update_executed_time_table=Mock())
        self.rec = dict(remaining_iterations=301., rate_iterations_per_s=1., debt_s=0)
        self.engine = NS(scheduler=s, records={1: self.rec}, interval=300, update=Mock(), reschedules={1})

    def test_no_event_preserves_accounting(self):
        e = self.engine
        self.assertTrue(quiet_round(e))
        step_without_decision(e)
        self.assertFalse(e.reschedules)
        e.update.assert_called_once()
        e.scheduler._update_timer.assert_called_once()
        e.scheduler._update_queue_time_table.assert_called_once()
        e.scheduler._update_executed_time_table.assert_called_once()

    def test_never_skip_an_event(self):
        self.rec["remaining_iterations"] = 300.
        self.assertFalse(quiet_round(self.engine))
        self.rec["debt_s"] = 10
        self.assertTrue(quiet_round(self.engine))
        for field in ("submit_init_job_queue", "ended_job_queue", "in_profile_job_queue",
                      "enable_ddl", "prepend_profile_overhead", "resched_time_debt_table"):
            with self.subTest(field=field):
                s = self.engine.scheduler
                previous = getattr(s, field)
                setattr(s, field, True)
                self.assertFalse(quiet_round(self.engine))
                setattr(s, field, previous)

    def test_rank_cutoff_restored_even_on_failure(self):
        threshold = scorer.EPS

        def trial():
            self.assertEqual(scorer.EPS, -float("inf"))
            raise RuntimeError("stop")

        s = NS(_running_jobs_upgrade_trial=trial)
        allow_nonpositive(s)
        with self.assertRaisesRegex(RuntimeError, "stop"):
            s._running_jobs_upgrade_trial()
        self.assertEqual(scorer.EPS, threshold)

    def test_ledger_recomputes_wait_cost_and_work(self):
        run = NS(origin=100, manifest={"rounds": 1}, metrics=dict(rounds=3, gpu_rounds_by_lookup={"exact": 2}),
                 jobs={"j": dict(input_iter=280, batch=1, arrive_round=0, completion_time_s=700,
                                 jct_s=600, changes=1, queue_s=300)})
        rows = [dict(round=i, interval_start_s=100 + 300*i, pending=[], running=[]) for i in range(3)]
        rows[0]["pending"] = ["j"]
        rows[1]["running"] = [dict(job="j", remaining_iterations=280, changed=True, nodes=[["a", 2]],
                                   evidence="exact", effective_samples_per_s=1., gpu_samples_per_s=2.)]
        self.assertEqual(audit_rows(run, rows)["queued_job_rounds"], 1)
        rows[1]["running"][0]["effective_samples_per_s"] = .95
        with self.assertRaisesRegex(ValueError, "completion"):
            audit_rows(run, rows)

    def test_experiment_plan(self):
        cells = list(matrix())
        self.assertEqual(len({c[0] for c in cells}), 42)
        self.assertEqual(sum(c[1] == 1440 for c in cells), 30)
        self.assertTrue(all(c[3] == 2901 or c[4] in ("host_aware", "share", "host_rank") for c in cells))

    def test_adjacent_requires_same_round_and_beneficiary(self):
        def move(i, job, score):
            return dict(round=i, kind="upgrade", selected=0, candidates=[[job, 1., score]], nodes=[["n", 1]])
        observations = list(adjacent([move(0, "a", -3), move(0, "b", 4), move(0, "b", 0),
                                      move(1, "b", 2), move(1, "a", 0), move(1, "a", 2)]))
        self.assertEqual([(d["round"], d["job"], d["log_index"]) for d in observations], [(1, "a", 4)])
