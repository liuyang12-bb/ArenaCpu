import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import write_json
from task3_1_analysis import Run, SOURCES
from task3_2_analysis import analyze, load_experiment, waiting


def trial(policy, seed=2901, cpu=3, ram=62.5, waits=(0, 300), jcts=(600, 1200), guards=0):
    m = dict.fromkeys(SOURCES, "fixture")
    m.update(rounds=1440, cpu=cpu, ram=ram, percent=50, seed=seed, supply=1.1, skip_rounds=0,
             input_map="cards", overhead="arena", policy=policy, swap_exceptions=guards,
             wall_seconds=1, execution_policy="prop" if policy == "prop" else "share")
    stats = dict(rounds=1440, stop_reason="drained", completed=2, submitted=2,
                 schedule_total_wall_s=.9, gpu_rounds_by_lookup={"exact": 10})
    jobs = {}
    for i, arrival in enumerate((0, 960)):
        name = f"job_{i}"
        jobs[name] = dict(job=name, arrive_round=arrival, batch=128, model_key="bert_128", family="bert",
                          requested_gpus=1, input_iter=500, k_samples_per_s=3, reference_seconds=100,
                          reference_device_key="1_a100", reference_source="requested_official_exact",
                          template=("cpu_cache_sensitive", "low_sensitivity")[i], changes=1,
                          remaining_iterations=0, jct_s=jcts[i], queue_s=waits[i],
                          start_time_s=300 * arrival + min(300, waits[i]),
                          completion_time_s=300 * arrival + jcts[i])
    return Run(f"{policy}_{cpu}_{seed}", m, stats, jobs, 0)


def save(folder, run):
    path = folder / run.name
    write_json(path / "run.json", run.manifest)
    write_json(path / "metrics.json", run.metrics)
    write_json(path / "jobs.json", list(run.jobs.values()))


class Task32Analysis(unittest.TestCase):
    def test_initial_wait_and_resume_wait(self):
        rows = list(trial("joint", waits=(0, 900)).jobs.values())
        w = waiting(rows)
        self.assertEqual((w["queued"], w["mean_initial_wait_s"], w["mean_resume_wait_s"]), (1, 150, 300))
        self.assertEqual((w["mean_queued_only_s"], w["max_queue_s"], w["p95_queue_s"]), (900, 900, 900))
        self.assertIsNone(waiting(rows[:1])["mean_queued_only_s"])
        many = [rows[0]] * 19 + [rows[1]]
        self.assertEqual(waiting(many)["p95_queue_s"], 0)
        rows[1]["start_time_s"] += 900
        with self.assertRaises(ValueError):
            waiting(rows)

    def test_matching_archives_no_mixed_budgets(self):
        with tempfile.TemporaryDirectory() as temp:
            new, old = Path(temp) / "new", Path(temp) / "old"
            save(new, trial("joint"))
            save(new, trial("host_rank"))
            save(new, trial("joint", cpu=12, ram=93.75))
            save(new, trial("host_rank", cpu=12, ram=93.75))
            for policy in ("prop", "host_rank", "share", "idle"):
                save(old, trial(policy))
            save(old, trial("share", cpu=12))
            save(old, trial("prop", seed=2902))
            fresh, controls = load_experiment(new, old)
            self.assertEqual({r.manifest["policy"] for r in controls}, {"share", "prop"})
            tables, audit = analyze(fresh, controls)
            self.assertEqual(audit["runs"], 6)
            extra = [r for r in tables["pairs"] if r["cpu"] == 12]
            self.assertEqual({r["control"] for r in extra}, {"host_rank"})
            self.assertTrue(all(r["beats_both"] is None for r in extra))

    def test_split_wait_and_residence_keep_original_queued_cohort(self):
        new = trial("joint_retry", waits=(0, 0), jcts=(600, 144600))
        control = trial("retry_only", waits=(0, 300), jcts=(600, 145500))
        tables, _ = analyze([new, control], [trial("host_rank")])
        split = next(r for r in tables["decomposition"] if r["control"] == "retry_only")
        self.assertEqual((split["submission_reduction_s"], split["drain_reduction_s"]), (0, 450))
        self.assertEqual((split["nonqueue_reduction_s"], split["control_queued"]), (300, 1))
        self.assertEqual(split["mean_jct_reduction_control_queued_s"], 900)

    def test_default_ablations_and_custom_direction(self):
        new = [trial(p) for p in ("joint_queue", "joint", "queue_only", "cpu_only")]
        old = [trial(p) for p in ("share", "host_rank", "prop")]
        tables, _ = analyze(new, old, [("cpu_only", "queue_only")])
        comparisons = {(r["policy"], r["control"]) for r in tables["pairs"] if r["scope"] == "all"}
        self.assertEqual(len(comparisons), 16)
        self.assertTrue({("joint_queue", "joint"), ("joint_queue", "queue_only"), ("joint", "cpu_only"),
                         ("cpu_only", "queue_only")}.issubset(comparisons))

    def test_joint_success_demands_both_controls_and_same_seed(self):
        new = [trial("joint_queue", seed=i, waits=(0, 0), jcts=(900, 600)) for i in (2901, 2902)]
        controls = [trial("share"), trial("host_rank"), trial("host_rank", 2902),
                    trial("share", 2902, waits=(0, 0), guards=1)]
        tables, audit = analyze(new, controls)
        self.assertEqual([r["beats_both"] for r in audit["joint"]], [True, False])
        row = next(r for r in tables["summary"] if r["scope"] == "all" and r["control"] == "share")
        self.assertEqual((row["pairs"], row["joint_improved_pairs"], row["beats_both_pairs"]), (2, 1, 1))
        self.assertEqual((row["unguarded_pairs"], row["share_slower_over_10pct"]), (1, 50))
        self.assertIsNone(row["mean_queue_gain_pct"])
        busy = next(r for r in tables["pairs"] if r["scope"] == "busy_arrivals")
        self.assertEqual((busy["jobs"], busy["mean_jct_gain_pct"], busy["no_longer_queued"]), (1, 50, 1))
        self.assertEqual((busy["mean_wait_on_control_queued_s"], busy["control_queued_wait_reduction_s"]), (0, 300))

    def test_changed_work_or_incomplete_runs_fail(self):
        control, new = trial("share"), trial("joint")
        new.jobs["job_0"]["batch"] += 1
        with self.assertRaises(ValueError):
            analyze([new], [control])
        with self.assertRaises(ValueError):
            analyze([trial("joint")])
        with self.assertRaises(ValueError):
            analyze([trial("joint"), trial("joint")], [control])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save(path, trial("joint"))
            control.metrics["stop_reason"] = "max_drain_rounds"
            save(path, control)
            with self.assertRaises(ValueError):
                load_experiment(path, None)
            control.metrics["stop_reason"] = "drained"
            control.jobs["job_0"]["completion_time_s"] += 1
            save(path, control)
            with self.assertRaises(ValueError):
                load_experiment(path, None)


if __name__ == "__main__":
    unittest.main()
