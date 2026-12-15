import tempfile
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import write_json
from task3_1_analysis import Run, SOURCES
from task3_3_analysis import POLICIES, analyze, conditional_ci, load_experiment


def fixture(trace="philly", seed=3301, skip=2000, rounds=8, cpu=3, no_queue=False, gain=300):
    runs = []
    start = 101 + skip * 300
    for policy in POLICIES:
        meta = dict.fromkeys(SOURCES, "source")
        meta.update(trace_type=trace, trace_filename=f"{trace}.csv", trace_sha256=f"{trace}_hash",
                    rounds=rounds, cpu=cpu, ram=62.5, percent=50, seed=seed, supply=1.1, skip_rounds=skip,
                    input_map="cards", overhead="arena", policy=policy, swap_exceptions=int(policy == "retry_only"),
                    wall_seconds=1, execution_policy="share")
        jobs = {}
        for i in range(rounds):
            name = f"job_{i}"
            wait = 0 if no_queue or policy == "joint_retry" else 300
            jct = 1800 - (gain if policy == "joint_retry" else 0)
            jobs[name] = dict(job=name, arrive_round=i, batch=128, model_key="bert_128", family="bert",
                              requested_gpus=1, input_iter=500, k_samples_per_s=3, reference_seconds=100,
                              reference_device_key="1_a100", reference_source="requested_official_exact",
                              template="cpu_sensitive", changes=1, remaining_iterations=0, jct_s=jct,
                              queue_s=wait, start_time_s=start + 300 * i + wait,
                              completion_time_s=start + 300 * i + jct)
        metrics = dict(rounds=rounds + 6, stop_reason="drained", completed=len(jobs), submitted=len(jobs),
                       schedule_total_wall_s=.9, gpu_rounds_by_lookup={"exact": 10})
        runs.append(Run(f"{trace}_{policy}_{seed}", meta, metrics, jobs, start))
    return runs


def pick(rows, scope="all", policy="joint_retry", control="share"):
    return next(r for r in rows if (r["scope"], r["policy"], r["control"]) == (scope, policy, control))


class Task33Analysis(unittest.TestCase):
    def test_cohort_local_bounds_and_followup_through_drain(self):
        runs = fixture(rounds=11)
        tables, audit = analyze(runs)
        self.assertEqual((audit["runs"], audit["groups"]), (4, 1))
        self.assertEqual(len(tables["pairs"]), 10)
        m = pick(tables["pairs"], "middle")
        self.assertEqual((m["cohort_start"], m["cohort_end_exclusive"], m["jobs"]), (2, 9, 7))
        self.assertEqual(m["submission_reduction_s"] + m["drain_reduction_s"], 300)
        self.assertGreater(m["drain_reduction_s"], 0)
        self.assertEqual((m["queued_pct"], m["control_queued_pct"]), (0, 100))
        self.assertEqual((m["mean_queued_only_s"], m["control_mean_queued_only_s"]), (None, 300))
        self.assertEqual((m["all_three_better"], m["guarded"]), (True, False))
        self.assertTrue(all(r["beats_all_controls_three_metrics"] for r in tables["joint"]))
        self.assertTrue(all(r["guarded"] for r in tables["joint"]))

    def test_no_wait_is_a_tie_and_invalid_percent_denominator(self):
        a = fixture(no_queue=True)
        b = fixture(seed=3302)
        tables, _ = analyze(a + b)
        row = pick(tables["window_summary"])
        self.assertEqual((row["zero_queue_ties"], row["queue_ties"], row["mean_queue_reduction_s"]), (1, 1, 150))
        self.assertEqual((row["all_three_wins"], row["mean_jct_wins"]), (1, 2))
        self.assertEqual(row["jct_p95_better_queue_no_worse"], 2)
        self.assertIsNone(row["mean_queue_gain_pct"])
        self.assertIsNone(row["mean_jct_gain_pct_lo95"])
        self.assertFalse(tables["joint"][0]["beats_both"])
        self.assertIsNone(pick(tables["summary"])["mean_queue_gain_pct"])

    def test_distinct_traces_window_equal_weight_and_scenario_counts(self):
        tables, audit = analyze(fixture() + fixture(seed=3302)
                                + fixture(trace="pai", skip=0, rounds=12, gain=-300))
        row = pick(tables["summary"])
        self.assertEqual((row["pairs"], row["windows"], row["mean_jct_reduction_s"]), (3, 2, 0))
        self.assertEqual((row["mean_jct_wins"], row["windows_jct_better"], row["windows_all_three_better"]), (2, 1, 1))
        self.assertEqual(set(audit["traces"]), {"philly", "pai"})
        self.assertEqual(pick(tables["summary"], control="retry_only")["unguarded_pairs"], 0)

    def test_seed_bootstrap_resamples_the_same_label_across_windows(self):
        rows = []
        for i in range(5):
            for value in (i, 4 - i):
                rows.append(dict(seed=3301 + i, mean_jct_gain_pct=value, p95_jct_gain_pct=value,
                                 mean_queue_reduction_s=value, mean_jct_reduction_s=value,
                                 p95_jct_reduction_s=value, mean_queue_gain_pct=None))
        ci = conditional_ci(rows)
        self.assertEqual((ci["mean_jct_gain_pct_lo95"], ci["mean_jct_gain_pct_hi95"]), (2, 2))
        self.assertIsNone(ci["mean_queue_gain_pct_lo95"])
        self.assertIsNone(conditional_ci(rows[:-2])["mean_jct_gain_pct_hi95"])

    def test_bad_pairs_and_overlapping_windows_rejected(self):
        for broken in (fixture()[:-1], fixture() + fixture(), fixture() + fixture(skip=2006)):
            with self.assertRaises(ValueError):
                analyze(broken)
        for field in ("trace_sha256", "trace_filename", "executor_sha256", "topology_sha256"):
            batch = fixture(seed=3302)
            batch[0].manifest[field] = "bad"
            with self.assertRaises(ValueError):
                analyze(fixture() + batch)
        batch = fixture()
        batch[-1].jobs["job_0"]["input_iter"] += 1
        with self.assertRaises(ValueError):
            analyze(batch)

    def test_incomplete_clock_or_drain_rejected_at_load(self):
        runs = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            for run in runs:
                out = parent / run.name
                write_json(out / "run.json", run.manifest)
                write_json(out / "metrics.json", run.metrics)
                write_json(out / "jobs.json", list(run.jobs.values()))
            fresh, old = load_experiment(parent, None)
            self.assertEqual((len(fresh), old), (4, []))
            self.assertEqual(analyze(fresh)[1]["groups"], 1)
            write_json(out / "metrics.json", dict(runs[-1].metrics, stop_reason="max_drain_rounds"))
            with self.assertRaises(ValueError):
                load_experiment(parent, None)
            write_json(out / "metrics.json", runs[-1].metrics)
            rows = list(runs[-1].jobs.values())
            rows[0]["completion_time_s"] -= 1
            write_json(out / "jobs.json", rows)
            with self.assertRaises(ValueError):
                load_experiment(parent, None)


if __name__ == "__main__":
    unittest.main()
