"""Task 4.3 pooled metrics, paired uncertainty, strict thresholds and timing checks."""
import csv
from pathlib import Path
from types import SimpleNamespace
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
from task3_1_analysis import SCENARIO, SOURCES
import task4_3_analysis as a


def block(rows):
    return np.array([(j, q, q/2, j/2) for j, q in rows], dtype=float)


def calculate(new, ref):
    w = a.weights(len(new))
    return a.contrast({}, list(range(len(new))), new, ref, a.sample(new, w), a.sample(ref, w))


def fixture(base):
    """Small synthetic audit with a quiet interval and a final settlement decision."""
    arms = ["share", "priority", "dynamic", "release", "joint", "noise"]
    plan = dict(stage="short", jobs=2, policies=arms, seeds=[4701, 4702], cells=12, mixes=[30], primary="joint")
    a.write_json(base/"freeze.json", plan)
    freeze = a.digest(base/"freeze.json")
    rows, files = [], {}
    for seed in plan["seeds"]:
        for i, p in enumerate(arms):
            path = base/"runs"/f"{p}_{seed}"
            path.mkdir(parents=True)
            n = (7, 6, 5, 5, 4, 5)[i]
            job = dict(arrive_round=0, batch=1, model_key="m", input_iter=3, family="vision", requested_gpus=1,
                       k_samples_per_s=6, reference_seconds=7, reference_device_key="a40", reference_source="exact",
                       template="t", remaining_iterations=0, changes=1, start_time_s=300, completion_time_s=n*300,
                       jct_s=n*300, queue_s=300)
            a.write_json(path/"jobs.json", [dict(job, job=k) for k in ("one", "two")])
            labels = dict(policy=p, seed=seed, mix=30, load=3, cpu=6)
            manifest = dict.fromkeys((*SCENARIO, *SOURCES), 1)
            manifest.update(**labels, rounds=2, labels_sha256="abc", freeze_sha256=freeze)
            a.write_json(path/"run.json", manifest)
            a.write_json(path/"metrics.json", dict(stop_reason="drained", submitted=2, completed=2,
                                                   rounds=n+1, schedule_total_wall_s=.06))
            a.write_json(path/"schedule.json", dict(durations_s=[.01]+[0.]*(n-1)+[.05]))
            files[path.name] = {k.name: a.digest(k) for k in path.iterdir()}
            rows.append(dict(**labels, run=path.name, jobs=2, rounds=n+1, slot_quiet_rounds=n-1,
                             slot_decisions=2, scheduler_s=.06, host_allocation_wall_s="" if not i else .01,
                             pressure_batches=int(p in ("dynamic", "joint"))))
    a.write_csv(base/"audit.csv", rows)
    a.write_json(base/"audit.json", dict(complete_matrix=True, freeze_sha256=freeze, files=files, jobs=24,
                 rounds=sum(r["rounds"] for r in rows), runs=12, budget_violations=0, rate_mismatches=0,
                 csv_sha256=a.digest(base/"audit.csv")))
    return plan


class Analysis43(unittest.TestCase):
    def test_pooled_ratio_and_tail_not_mean_of_window_gains_or_quantiles(self):
        # The high JCT appears only once in 20 jobs, below the pooled nearest-rank cutoff.
        x = [block([(70, 10)]*10), block([(70, 10)]*9+[(270, 10)])]
        y = [block([(100, 0)]*10), block([(200, 20)]*10)]
        r, windows = calculate(x, y)
        self.assertEqual(r["p95_jct_s"], 70)
        self.assertEqual(r["control_p95_jct_s"], 200)
        self.assertAlmostEqual(r["gain_pct"], 100*(1-80/150))
        self.assertEqual([row["gain_pct"] for row in windows], [30., 55.])
        self.assertEqual((r["lo95"], r["hi95"]), (30., 55.))
        self.assertEqual((r["over30_hits"], r["over25_no_regressions"]), (1, 0))
        self.assertEqual((r["loo_min_mean_jct_gain_pct"], r["loo_max_mean_jct_gain_pct"]), (30., 55.))
        self.assertIsNone(r["mean_queue_gain_pct_lo95"])
        self.assertEqual(r["mean_queue_gain_pct"], 0.)
        self.assertEqual(r["mean_initial_wait_pp"]+r["mean_resume_wait_pp"], r["mean_queue_pp"])
        self.assertAlmostEqual(r["mean_queue_pp"]+r["mean_run_pp"], r["gain_pct"])
        self.assertAlmostEqual(r["submission_pp"]+r["drain_pp"], r["gain_pct"])

    def test_one_window_and_strict_hits(self):
        for target in (20, 25, 30):
            r, _ = calculate([block([(100-target, 0)])], [block([(100, 0)])])
            self.assertEqual(r[f"over{target}_hits"], 0)
            for k in ("lo95", "hi95", "mean_queue_gain_pct", "loo_min_mean_jct_gain_pct"):
                self.assertIsNone(r[k])
        r, _ = calculate([block([(50, 0)])], [block([(100, 0)])])
        self.assertEqual(r["over30_no_regressions"], 1)

    def test_synchronized_resampling_and_unpaired_input(self):
        r, _ = calculate([block([(40, 5)]), block([(200, 10)])], [block([(80, 10)]), block([(400, 20)])])
        self.assertEqual((r["gain_pct"], r["lo95"], r["hi95"]), (50., 50., 50.))
        self.assertTrue(r["over30_point_and_lower95"] and r["over30_all_windows"])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            calculate([block([(30, 0)])], [block([(40, 0), (20, 0)])])

    def test_strict_lower_bound_and_selection_contrasts(self):
        result, _ = calculate([block([(75, 10)]), block([(60, 10)])], [block([(100, 20)])]*2)
        self.assertTrue(result["over25"])
        self.assertEqual((result["lo95"], result["over25_hits"]), (25., 1))
        self.assertFalse(result["over25_all_windows"] or result["over25_point_and_lower95"])
        arms = ["share", "priority", "dynamic", "release", "joint"]
        dev = a.comparisons(dict(stage="dev", primary="priority", policies=arms))
        self.assertEqual(len(dev), 7)
        self.assertNotIn(("priority", "priority"), dev)
        test = a.comparisons(dict(stage="test", primary="release", policies=arms+["noise"]))
        self.assertIn(("noise", "release"), test)
        self.assertNotIn(("noise", "joint"), test)

    def test_start_and_interruption_split(self):
        job = dict(jct_s=2100, queue_s=900, start_time_s=800, completion_time_s=2600,
                   arrive_round=1, remaining_iterations=0)
        run = SimpleNamespace(manifest={"rounds": 4}, jobs={"x": job})
        result = a.sample([a.pack(run)], a.weights(1))
        self.assertEqual([result[k][0] for k in a.PARTS], [300, 600, 1200, 900, 1200])
        job["remaining_iterations"] = 1
        with self.assertRaisesRegex(ValueError, "Undrained"):
            a.pack(run)

    def test_matrix_coverage_pinned_input_and_quiet_intervals(self):
        def folder(root, cell):
            return root/"runs"/f"{cell.policy}_{cell.seed}"

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            plan = fixture(base)
            with patch.object(a.m, "verify", return_value=plan), patch.object(a.m, "folder", folder):
                info = a.analyze(base)
                self.assertEqual(len(info["comparisons"]), 10)
                self.assertIn(("noise", "joint"), info["comparisons"])
                for name, expected in info["output_sha256"].items():
                    self.assertEqual(a.digest(base/name), expected)
                with (base/"summary.csv").open(encoding="utf8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 10)
                self.assertAlmostEqual(float(rows[0]["gain_pct"]), 100/7)
                with (base/"actions.csv").open(encoding="utf8") as stream:
                    stats = {r["policy"]: r for r in csv.DictReader(stream)}
                self.assertAlmostEqual(float(stats["share"]["mean_decision_ms"]), 30.)
                self.assertAlmostEqual(float(stats["share"]["p95_decision_ms"]), 50.)
                self.assertEqual(stats["joint"]["pressure_batches"], "2")
                (base/"runs/share_4701/schedule.json").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "Changed replay"):
                    a.analyze(base)
