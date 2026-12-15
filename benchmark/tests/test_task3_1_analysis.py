from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import write_json
from task3_1_analysis import Run, SOURCES, analyze, check_pair, load_run, measure


def trial(policy, seed=2901, jct=(1200, 2400), guards=0):
    m = dict.fromkeys(SOURCES, "fixture")
    m.update(rounds=1440, cpu=6, ram=62.5, percent=50, seed=seed, supply=1.1,
             skip_rounds=0, input_map="cards", overhead="arena", policy=policy,
             execution_policy="prop" if policy == "prop" else "share", swap_exceptions=guards,
             wall_seconds=3, policy_sha256="policy", launcher_sha256="launcher")
    s = dict(rounds=1450, schedule_total_wall_s=2, gpu_rounds_by_lookup={"exact": 10},
             submitted=2, completed=2, stop_reason="drained")
    jobs = {}
    for i, arrival in enumerate((0, 960)):
        name = f"j{i}"
        jobs[name] = dict(job=name, arrive_round=arrival, batch=256, model_key="bert_256", family="bert",
                          requested_gpus=1, input_iter=100, k_samples_per_s=3, reference_seconds=100,
                          reference_device_key="1_a100", reference_source="requested_official_exact",
                          template=("cpu_sensitive", "low_sensitivity")[i], changes=0, remaining_iterations=0,
                          jct_s=jct[i], queue_s=0, start_time_s=300 * arrival,
                          completion_time_s=300 * arrival + jct[i])
    return Run(f"{policy}_{seed}", m, s, jobs, 0)


class Task31Analysis(unittest.TestCase):
    def test_nearest_rank_and_elapsed_makespan(self):
        rows = [dict(jct_s=i, completion_time_s=i + 50, queue_s=0, changes=0) for i in range(1, 21)]
        self.assertEqual(measure(rows)["p95_jct_s"], 19)
        self.assertEqual(measure(rows)["makespan_s"], 20)

    def test_only_drained_coherent_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            run = trial("share")
            rows = list(run.jobs.values())
            write_json(out / "run.json", run.manifest)
            write_json(out / "metrics.json", run.metrics)
            write_json(out / "jobs.json", rows)
            self.assertEqual(load_run(out).jobs, run.jobs)
            for broken in ([rows[0], rows[0]], [rows[0], dict(rows[1], remaining_iterations=.1)],
                           [rows[0], dict(rows[1], arrive_round=962)]):
                write_json(out / "jobs.json", broken)
                with self.assertRaises(ValueError):
                    load_run(out)
            write_json(out / "jobs.json", rows)
            write_json(out / "metrics.json", dict(run.metrics, stop_reason="max_drain_rounds"))
            with self.assertRaises(ValueError):
                load_run(out)

    def test_cannot_pair_different_work_or_policy_rule(self):
        share, host = trial("share"), trial("host_aware")
        host.jobs["j1"]["input_iter"] += 1
        with self.assertRaises(ValueError):
            check_pair(host, share)
        host = trial("host_aware")
        host.manifest["execution_policy"] = "prop"
        with self.assertRaises(ValueError):
            analyze([share, host])

    def test_paired_gains_and_tail_costs(self):
        runs = [trial(p) for p in ("share", "prop", "idle", "gpu_norm")]
        host = trial("host_aware", jct=(300, 3000), guards=1)
        host.jobs = dict(reversed(host.jobs.items()))
        tables, audit = analyze(runs + [host])
        self.assertEqual(audit["groups"][0]["missing_main"], [])
        host_rows = {r["control"]: r for r in tables["pairs"] if r["policy"] == "host_aware"
                     and r["scope"] == "all"}
        self.assertEqual(set(host_rows), {"share", "prop", "idle", "gpu_norm"})
        row = host_rows["share"]
        self.assertAlmostEqual(row["mean_jct_gain_pct"], 100 * (1 - 3300 / 3600))
        self.assertEqual(row["p95_jct_gain_pct"], -25)
        self.assertIsNone(row["mean_queue_gain_pct"])
        self.assertTrue(row["guarded"])
        self.assertEqual((row["slower_over_10pct"], row["largest_slowdown_job"]), (1, "j1"))
        tail = next(r for r in tables["pairs"] if r["policy"] == "host_aware" and r["scope"] == "busy_arrivals")
        self.assertEqual((tail["jobs"], tail["mean_jct_gain_pct"]), (1, -25))

    def test_aggregate_respects_seeds_and_reports_missing_controls(self):
        runs = [trial("share"), trial("host_aware", jct=(600, 1200)),
                trial("share", 2902, jct=(600, 1200)), trial("host_aware", 2902, guards=1)]
        tables, audit = analyze(runs)
        row = next(r for r in tables["summary"] if r["scope"] == "all")
        self.assertEqual(row["mean_jct_gain_pct"], -25)
        self.assertEqual((row["pairs"], row["improved_pairs"], row["unguarded_pairs"]), (2, 1, 1))
        self.assertIn("gpu_norm", audit["groups"][0]["missing_main"])
        with self.assertRaises(ValueError):
            analyze(runs + [trial("share")])


if __name__ == "__main__":
    unittest.main()
