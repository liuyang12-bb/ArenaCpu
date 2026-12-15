"""Task 3.6 paired-window estimands, thresholds and coverage."""
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import Run, SOURCES
import task3_6_analysis as analysis
import task3_6_matrix as matrix


def cells(seeds, cpus=(6,)):
    return tuple(matrix.Cell("high", cpu, seed, policy)
                 for seed in seeds for cpu in cpus for policy in matrix.POLICIES)


def fixture(selection):
    runs = []
    for scenario, cpu, seed, policy in selection:
        manifest = dict.fromkeys(SOURCES, "fixed")
        manifest.update(scenario=scenario, seed=seed, cpu=cpu, ram=62.5, percent=50, supply=1.1,
                        skip_rounds=0, input_map="cards", overhead="arena", rounds=5, policy=policy,
                        execution_policy="share", wall_seconds=2, invalid_candidates=0,
                        swap_exceptions=int(policy == "preview" and seed == 3602), trace_sha256=str(seed))
        jobs = {}
        for i, width in enumerate((1, 2, 4, 8, 16)):
            name, t = f"job_{i}", i * 300
            new = policy == "preview"
            jct = (2400 if new else 3000) if seed == 3601 else (7200 if new else 12000)
            wait = (300 if new else 600) if seed == 3601 else 0
            jobs[name] = dict(job=name, arrive_round=i, batch=128, model_key="bert", family="bert",
                              input_iter=500, requested_gpus=width, k_samples_per_s=100,
                              reference_seconds=seed, reference_device_key="1_a100",
                              reference_source="requested_official_exact", template="cpu_sensitive",
                              remaining_iterations=0, changes=0, jct_s=jct, queue_s=wait,
                              start_time_s=t + min(wait, 300), completion_time_s=t + jct)
        stats = dict(rounds=50, stop_reason="drained", submitted=5, completed=5, schedule_mean_wall_s=.01,
                     schedule_p95_wall_s=.02, assigned_gpu_pct=99., full_rounds=2, full_rounds_pct=40.,
                     schedule_total_wall_s=.5, gpu_rounds_by_lookup={"exact": 90, "native_fallback": 10})
        runs.append(Run(f"{scenario}_c{cpu}_s{seed}_{policy}", manifest, stats, jobs, 0))
    return runs


def primary(rows, scope="all"):
    row, = (r for r in rows if r["scope"] == scope and r["policy"] == "preview" and r["control"] == "share")
    return row


class Task36Analysis(unittest.TestCase):
    def test_pooled_ratio_not_mean_of_percentages_and_strict_threshold(self):
        seeds = (3601, 3602)
        selection = cells(seeds)
        with patch.multiple(matrix, SEEDS=seeds, CELLS=selection):
            tables, meta = analysis.analyze(fixture(selection))
        self.assertEqual((meta["groups"], meta["runs"]), (2, 8))
        self.assertEqual(len({(r["policy"], r["control"]) for r in tables["summary"]}), 6)
        row = primary(tables["summary"])
        self.assertEqual((row["jobs"], row["pairs"], row["guarded_pairs"]), (10, 2, 1))
        self.assertEqual((row["mean_jct_gain_pct"], row["seed_mean_jct_gain_pct"]), (36., 30.))
        self.assertEqual((row["loo_min_mean_jct_gain_pct"], row["loo_max_mean_jct_gain_pct"]), (20., 40.))
        self.assertEqual(row["p95_jct_gain_pct"], 40.)
        self.assertEqual((row["mean_jct_wins"], row["target_hits"], row["target_no_regressions"]), (2, 1, 1))
        self.assertEqual((row["queue_wins"], row["all_three_wins"]), (1, 1))
        self.assertEqual((row["queue_ties"], row["queue_losses"]), (1, 0))
        self.assertIsNone(row["lower95_exceeds_target"])
        self.assertIsNone(row["mean_jct_gain_pct_lo95"])
        self.assertEqual((row["mean_queue_gain_pct"], row["p95_queue_gain_pct"]), (50., 50.))
        self.assertIsNone(row["seed_mean_queue_gain_pct"])
        self.assertEqual((row["mean_initial_wait_reduction_s"], row["mean_resume_wait_reduction_s"]), (0, 150))
        self.assertEqual((row["max_queue_s"], row["control_max_queue_s"]), (300, 600))
        self.assertEqual([primary(tables["summary"], k)["jobs"] for k in ("1-4", "8-16", "2")], [6, 4, 2])

    def test_tail_and_slowdown_can_worsen_even_with_target_hit(self):
        seeds = (3601,)
        selection = cells(seeds)
        runs = fixture(selection)
        preview = next(r for r in runs if r.manifest["policy"] == "preview")
        for i, r in enumerate(preview.jobs.values()):
            r["jct_s"] = 3600 if i == 0 else 1200
            r["completion_time_s"] = i * 300 + r["jct_s"]
        with patch.multiple(matrix, SEEDS=seeds, CELLS=selection):
            tables, _ = analysis.analyze(runs)
        row = primary(tables["summary"])
        self.assertEqual((row["mean_jct_gain_pct"], row["p95_jct_gain_pct"]), (44., -20.))
        self.assertEqual((row["target_hits"], row["target_no_regressions"]), (1, 0))
        self.assertEqual(row["p95_jct_losses"], 1)
        self.assertEqual(row["share_slower_over_10pct"], 20.)
        self.assertFalse(row["target_and_no_regressions"])

    def test_resampling_recomputes_nearest_rank_for_entire_selected_blocks(self):
        jobs = [[1] * 19 + [200], [2, 7], [101], [10, 37], [99, 100]]
        w = analysis.weights(len(jobs))
        means, p95 = analysis.distribution(jobs, w)
        self.assertEqual(len(w), 5001)
        for i in (0, 1, 2, 713, 1923, 2989, 5000):
            sample = sorted(x for block, count in zip(jobs, w[i]) for x in block * int(count))
            self.assertEqual(p95[i], sample[(95 * len(sample) + 99) // 100 - 1])
            self.assertAlmostEqual(means[i], sum(sample) / len(sample))

    def test_bootstrap_preserves_pairs_and_undefined_queue_gain(self):
        seeds = tuple(range(3601, 3606))
        selection = cells(seeds)
        with patch.multiple(matrix, SEEDS=seeds, CELLS=selection):
            tables, _ = analysis.analyze(fixture(selection))
        row = primary(tables["summary"])
        self.assertTrue(20 <= row["mean_jct_gain_pct_lo95"] < row["mean_jct_gain_pct_hi95"] <= 40)
        self.assertTrue(row["lower95_exceeds_target"])
        self.assertIsNone(row["mean_queue_gain_pct_lo95"])
        self.assertEqual(row["mean_queue_reduction_s_lo95"], 0)
        self.assertEqual(row["p95_queue_reduction_s_hi95"], 300)

    def test_missing_duplicated_and_mismatched_cells_are_rejected(self):
        selection = cells((3601, 3602), (6, 3))
        with patch.object(matrix, "CELLS", selection):
            runs = fixture(selection)
            with self.assertRaisesRegex(ValueError, "Missing"):
                analysis.validate(runs[:-4])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                analysis.validate(runs + runs[:1])
            runs[-1].jobs["job_1"]["template"] = "other"
            with self.assertRaisesRegex(ValueError, "different inputs"):
                analysis.validate(runs)
            for run in runs[-4:]:
                run.jobs["job_1"]["template"] = "other"
            with self.assertRaisesRegex(ValueError, "across budgets"):
                analysis.validate(runs)

    def test_submission_occupancy_excludes_drain(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with gzip.open(path / "rounds.jsonl.gz", "wt", encoding="utf8") as stream:
                for i, used in enumerate([4, 2, 8]):
                    print(json.dumps(dict(round=i, running=[dict(nodes=[["node", used]])])), file=stream)
            self.assertEqual(analysis.occupancy(path, 2, 4),
                             dict(assigned_gpu_pct=75., full_rounds=1, full_rounds_pct=50.))
            with self.assertRaisesRegex(ValueError, "GPU ledger"):
                analysis.occupancy(path, 3, 4)

    def test_cli_requires_complete_drained_replays_and_valid_schedule(self):
        seeds = (3601, 3602)
        selection = cells(seeds)
        with TemporaryDirectory() as tmp, patch.multiple(matrix, SEEDS=seeds, CELLS=selection, JOBS=5), \
                patch.object(sys, "argv", ["analysis", "--base", tmp]), patch.object(analysis, "code", return_value="v"):
            base = Path(tmp)
            plan = dict(cells=len(selection), capacity=320, inputs={},
                        primary=dict(scenario="high", cpu=6, policy="preview", control="share", strict_goal_pct=20))
            for seed in seeds:
                folder = matrix.inputs(base, matrix.Cell("high", 6, seed, "share"))
                meta = dict(seed=seed, scenario="high", rounds=5, jobs=5, trace_sha256=str(seed),
                            topology_sha256="fixed")
                plan["inputs"][folder.name] = meta
                write_json(folder / "meta.json", meta)
            write_json(base / "freeze.json", plan)
            for cell, run in zip(selection, fixture(selection)):
                path = matrix.folder(base, cell)
                run.manifest.update(task36_sha256="v", matrix36_sha256="v", freeze_sha256=digest(base / "freeze.json"))
                write_json(path / "run.json", run.manifest)
                write_json(path / "metrics.json", run.metrics)
                write_json(path / "jobs.json", list(run.jobs.values()))
                write_json(path / "policy.json", {})
                write_json(path / "schedule.json", dict(durations_s=[.01] * 50))
                with gzip.open(path / "rounds.jsonl.gz", "wt", encoding="utf8") as stream:
                    for t in range(5):
                        print(json.dumps(dict(round=t, running=[])), file=stream)
            analysis.main()
            result = read_json(base / "analysis.json")["primary"]
            self.assertEqual((result["mean_jct_gain_pct"], result["jobs"]), (36., 10))
            self.assertTrue(all((base / (name + ".csv")).is_file() for name in ("summary", "pairs", "runs")))
            write_json(path / "schedule.json", dict(durations_s=[.01] * 49))
            with self.assertRaisesRegex(ValueError, "scheduler durations"):
                analysis.main()
            write_json(path / "metrics.json", dict(run.metrics, stop_reason="timeout"))
            with self.assertRaisesRegex(ValueError, "incomplete drain"):
                analysis.main()


if __name__ == "__main__":
    unittest.main()
