"""Synthetic Task 3.5 decisions with independent answers and deliberately broken ledgers."""
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_5_trials as a


NODES = {"n": ("gpu", 2)}
RATES = {"model": {"1_gpu_1_n_1_d": (10., True), "1_gpu_1_n_2_d": (20., True)}}
CAT = dict(cpu_per_gpu=[1, 3, 5, 6], ram_gb_per_gpu=[62.5],
           templates={"t": {"fractions": [[.3], [.5], [1.], [1.]]}})
JOB = dict(batch=10, input_iter=10000, requested_gpus=2, reference_seconds=5000., k_samples_per_s=20.,
           template="t", model_key="model", arrive_round=0, completion_time_s=12000)


def plan(n, cpu=3):
    rate = n * (5 if cpu == 3 else 10)
    return dict(gpu="gpu", cards=n, nodes=[["n", n, cpu * n, 62.5 * n]], gpu_rate=n * 10.,
                host_rate=rate, rate=rate, cpu_only_ceiling=10., tune_s=10 * n)


def protected():
    t = dict(kind="upgrade", round=2, selected=0, shared_pick=1, preview_pick=0,
             unprotected_pick=1, unfiltered_pick=0, job="k", rows=[[3., 4., 3., 4.], [4., 1., 2.5, 1.]], cpu=[])
    d = dict(kind="upgrade", round=2, selected=0, arena=0, candidates=[["k", 2., 3.], ["j", 1., 2.5]],
             nodes=[["n", 1]])
    e = dict(kind="option", job="j", round=2, selected=False, previous=False, final_pick="k", original_pick="k",
             before=plan(1), after=plan(2), projected_s=1000., tail_s=4000., factor=.25,
             peer_loss_s=0., pending=0, own_s=2., net_s=2., bonus_s=2., applied_s=.5, target_rate=10.,
             credit_s=3., step=7, filtered=False, remaining_iterations=400.)
    return t, d, e


def filtered():
    record = dict(index=0, job="j", before=plan(1, 5), after=plan(2), shared_rate=5.,
                  same_ram_rate=5., own_s=-2., net_s=-1.)
    t = dict(kind="upgrade", round=2, selected=1, shared_pick=0, preview_pick=0,
             unprotected_pick=1, unfiltered_pick=0, job="k", rows=[[3., -1., 3., -1.], [-2.] * 4],
             cpu=[record])
    d = dict(kind="upgrade", round=2, selected=1, arena=0, candidates=[["j", 2., None], ["k", 1., -2.]],
             nodes=[["n", 1]])
    return t, d


class TrialTests(unittest.TestCase):
    def test_telemetry_and_paired_streams(self):
        t, d, e = protected()
        with TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "runs" / "philly_c6_s2901_protect"
            path.mkdir(parents=True)
            run = SimpleNamespace(name=path.name, jobs={"j": JOB}, manifest=dict(
                policy="protect", cpu=3, ram=62.5, input_map="cards", seed=2901, skip_rounds=0, rounds=1440))
            catalog = folder / "catalog.json"
            catalog.write_text(json.dumps(CAT))
            for name, rec in (("trials", t), ("events", e), ("decisions", d)):
                with gzip.open(path / (name + ".jsonl.gz"), "wt") as stream:
                    print(json.dumps(rec), file=stream)
            (path / "admissions.jsonl").write_text(json.dumps(dict(job="j", round=1)))
            for name in ("jobs", "run", "metrics"):
                (path / (name + ".json")).write_text("{}")
            (path / "policy.json").write_text(json.dumps(dict(
                upgrade_with_options=1, upgrade_candidates=2, intervention={"changed_steps": 0})))
            counts = dict(option=1, protected_bonus=1, trials=1, upgrade=1)
            tele = path / "telemetry.json"
            tele.write_text(json.dumps(dict(counts=counts)))
            oracle = dict(gpu_rates_sha256="test"), RATES
            with patch.object(a, "load_run", return_value=run), patch.object(a, "CATALOG", catalog), \
                 patch.object(a, "topology", return_value=NODES), patch.object(a, "load_rates", return_value=oracle):
                result = a.audit("dev", folder)
                row, = result["groups"]
                self.assertEqual(row["protected_s"], 1.5)
                self.assertEqual(row["protection_changes"], 1)
                self.assertEqual(row["preview_upgrade_changes"], 1)
                self.assertTrue((folder / "trials_audit.json").exists())
                self.assertTrue((folder / "summary_trials.csv").exists())
                tele.write_text(json.dumps(dict(counts=dict(counts, option=0))))
                with self.assertRaisesRegex(ValueError, "Telemetry"):
                    a.audit("dev", folder)

    def test_correct_gpu_tie_break_and_order(self):
        rows = [[2.], [2.], [2.], [None]]
        candidates = [["a", 1], ["b", 5], ["c", 5], ["d", 8]]
        self.assertEqual(a.pick(rows, candidates, 0), 1)
        self.assertEqual(a.pick(rows, candidates, 0, {1}), 2)
        self.assertIsNone(a.pick(rows, candidates, 0, {0, 1, 2}))

    def test_cpu_substitution_and_no_replacement(self):
        t, d = filtered()
        stats = Counter()
        a.reconcile([t], [d], "cpu_first", [], {}, stats)
        self.assertEqual((stats["filtered"], stats["cpu_changes"], stats["cpu_replacements"]), (1, 1, 1))
        self.assertEqual(stats["skipped_candidate_cards"], 1)
        t.update(job=None, selected=None, rows=t["rows"][:1], unprotected_pick=None)
        d.update(selected=None, candidates=d["candidates"][:1], nodes=[])
        a.check_trial(t, d, "fixed_ram", stats)
        self.assertEqual(stats["cpu_stops"], 1)
        t["cpu"][0]["net_s"] = 1.
        with self.assertRaisesRegex(ValueError, "CPU alternative"):
            a.check_trial(t, d, "fixed_ram", Counter())

    def test_tracked_and_filtered(self):
        t, d = filtered()
        e = dict(protected()[-1], net_s=-1., own_s=-2., credit_s=0., applied_s=0., bonus_s=0.,
                 before=plan(1, 5), filtered=True)
        stats = Counter()
        a.reconcile([t], [d], "combined", [e], {"j": 1}, stats)
        self.assertEqual(stats["filtered_options"], 1)
        with self.assertRaisesRegex(ValueError, "Missing tracked"):
            a.reconcile([t], [d], "combined", [], {"j": 1}, Counter())

    def test_verified_arrival_and_missing_trial(self):
        d = dict(kind="arrival", round=1, selected=1, arena=0, job="a", scores=[1., 2.])
        t = dict(kind="arrival", round=1, selected=1, job="a", shared_pick=0, preview_pick=1,
                 unprotected_pick=1, unfiltered_pick=1, cpu=[], rows=[[1.] * 4, [0., 2., 0., 2.]])
        stats = Counter()
        a.reconcile([t], [d], "preview", [], {}, stats)
        self.assertEqual(stats["preview_arrival_changes"], 1)
        with self.assertRaisesRegex(ValueError, "Arrival score"):
            a.check_trial(t, d, "reference", Counter())
        with self.assertRaisesRegex(ValueError, "missing paired trial"):
            a.reconcile([], [d], "preview", [], {}, Counter())

    def test_bad_factor_winner_and_missing_job(self):
        t, d, e = protected()
        with self.assertRaisesRegex(ValueError, "protection factor"):
            a.check_trial(t, d, "protect", Counter(), [(1, dict(e, factor=1.))])
        with self.assertRaisesRegex(ValueError, "upgrade ranking"):
            a.check_trial(dict(t, preview_pick=1), d, "protect", Counter(), [(1, e)])
        with self.assertRaisesRegex(ValueError, "tracked option"):
            a.reconcile([t], [d], "protect", [dict(e, job="x")], {"j": 1}, Counter())

    def test_occupancy_and_bad_trial_rates(self):
        item = filtered()[0]["cpu"][0]
        host = a.HostModel(CAT, "share", 3, 62.5, "cards")
        a.check_cpu_references(item, JOB, host, NODES)
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            a.check_cpu_references(dict(item, same_ram_rate=4.), JOB, host, NODES)
        p = deepcopy(item["before"])
        p["cpu_only_ceiling"] = 12.
        with self.assertRaisesRegex(ValueError, "ceiling"):
            a.verify_plan(p, JOB, host, NODES, RATES)


if __name__ == "__main__":
    unittest.main()
