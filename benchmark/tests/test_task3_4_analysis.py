import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import read_json, write_json
from task3_1_analysis import Run, SOURCES
from task3_4_analysis import COMPARISONS, POLICIES, analyze, main


def fixture(seed=1, cpu=6, base=3000, wait=300):
    batch = []
    for policy in POLICIES:
        meta = dict.fromkeys(SOURCES, "pinned")
        meta.update(trace_type="philly", rounds=8, skip_rounds=0, cpu=cpu, ram=62.5,
                    percent=50, supply=1.1, input_map="cards", overhead="arena", seed=seed,
                    policy=policy, execution_policy="share", wall_seconds=10, swap_exceptions=0,
                    final_state_sha256="checked", invalid_candidates=int(policy == "combined"))
        adjustment = {"joint_retry": (-300, 0, 300, 600, 1200), "combined": (-600, 0, 300, 300, 1800),
                      "admit": (-300,) * 5}.get(policy, (0,) * 5)
        jobs = {}
        for i, cards in enumerate((1, 2, 4, 8, 16)):
            name, t = f"job_{i}", i * 300
            queue = 0 if policy in ("combined", "admit") else wait
            jct = base + adjustment[i]
            jobs[name] = dict(job=name, arrive_round=i, batch=128, model_key="bert", family="bert",
                              input_iter=500, requested_gpus=cards, k_samples_per_s=100,
                              reference_seconds=1800, reference_device_key="1_a100",
                              reference_source="requested_official_exact", template=f"label{seed}",
                              remaining_iterations=0, changes=0, jct_s=jct, queue_s=queue,
                              start_time_s=t + queue, completion_time_s=t + jct)
        stats = dict(rounds=30, stop_reason="drained", submitted=5, completed=5,
                     schedule_total_wall_s=3, gpu_rounds_by_lookup={"exact": 90, "native_fallback": 10})
        batch.append(Run(f"{seed}_{cpu}_{policy}", meta, stats, jobs, 0))
    return batch


def pick(rows, scope="all", policy="combined", control="joint_retry", cpu=6):
    match, = (r for r in rows if (r["scope"], r["policy"], r["control"], r["cpu"])
              == (scope, policy, control, cpu))
    return match


class Task34Analysis(unittest.TestCase):
    def test_exact_pairs_initial_gpu_bands_and_harm_reference(self):
        tables, audit = analyze(fixture())
        self.assertEqual((audit["groups"], len(tables["runs"]), len(tables["pairs"])), (1, 7, 13 * 8))
        self.assertEqual(len(set(COMPARISONS)), 13)
        self.assertEqual({c for p, c in COMPARISONS if p == "combined"}, set(POLICIES) - {"combined"})
        rows = tables["pairs"]
        self.assertEqual([pick(rows, k)["jobs"] for k in ("all", "1-4", "8-16", "16")], [5, 3, 2, 1])
        full = pick(rows)
        # Exactly 10% slower than Share is not counted. Compare both strategies to the same Share.
        self.assertEqual((full["vs_share_slower_over_10pct"], full["control_vs_share_slower_over_10pct"],
                          full["slower_reduction_vs_share_pp"]), (20, 40, 20))
        self.assertEqual(pick(rows, "8")["share_slower_over_10pct"], 0)
        self.assertEqual(pick(rows, "8")["slower_reduction_vs_share_pp"], 100)
        self.assertEqual((full["faster_pct"], full["equal_pct"], full["slower_pct"]), (40, 40, 20))
        self.assertEqual((full["mean_jct_reduction_s"], full["p95_jct_reduction_s"]), (0, -600))
        self.assertEqual((full["mean_queue_reduction_s"], full["mean_run_reduction_s"]), (300, -300))
        self.assertAlmostEqual(full["run_speed_gain_pct"], 100 * (3060 / 3360 - 1))
        self.assertEqual((full["queue_better_jct_worse"], pick(rows, "16")["queue_better_jct_worse_pct"]), (1, 100))

    def test_equal_seed_weights_zero_wait_and_guard_accounting(self):
        other = fixture(seed=2, base=6000, wait=0)
        other[-1].manifest["swap_exceptions"] = [1, 2]
        tables, audit = analyze(other + fixture(cpu=3) + fixture())
        self.assertEqual((audit["groups"], len(tables["overhead"])), (3, 14))
        summary = tables["summary"]
        row = pick(summary, policy="admit", control="share")
        self.assertEqual((row["seeds"], row["pairs"], row["jobs"], row["jobs_per_seed"]), ("1|2", 2, 10, 5))
        self.assertEqual((row["mean_jct_gain_pct"], row["min_mean_jct_gain_pct"], row["max_mean_jct_gain_pct"]),
                         (7.5, 5, 10))
        self.assertEqual((row["mean_jct_wins"], row["zero_queue_ties"], row["all_three_wins"]), (2, 1, 1))
        self.assertIsNone(row["mean_queue_gain_pct"])
        self.assertIsNone(row["mean_jct_gain_pct_lo95"])
        self.assertEqual((pick(summary)["unguarded_pairs"], pick(summary, cpu=3)["pairs"]), (1, 1))
        info, = (r for r in tables["overhead"] if r["policy"] == "combined" and r["cpu"] == 6)
        self.assertEqual((info["guarded_runs"], info["total_swap_exceptions"], info["total_invalid_candidates"]),
                         (1, 2, 2))
        self.assertEqual((info["schedule_mean_wall_s"], info["fallback_gpu_rounds_pct"]), (.1, 10))

    def test_reject_bad_sources_or_incomplete_pairs(self):
        for bad in ([], fixture()[:-1], fixture() + fixture()[:1]):
            with self.assertRaises(ValueError):
                analyze(bad)
        for field in ("trace_type", "execution_policy", "topology_sha256", "final_state_sha256"):
            batch = fixture()
            batch[0].manifest[field] = "changed"
            with self.assertRaises(ValueError):
                analyze(batch)
        for count in (1, 7):
            batch = fixture(seed=2)
            for r in batch[:count]:
                r.jobs["job_0"]["input_iter"] += 1
            with self.assertRaises(ValueError):
                analyze(fixture() + batch)

    def test_cli_loads_only_local_complete_replays(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            runs = out / "runs"
            for r in fixture():
                folder = runs / r.name
                write_json(folder / "run.json", r.manifest)
                write_json(folder / "metrics.json", r.metrics)
                write_json(folder / "jobs.json", list(r.jobs.values()))
                write_json(folder / "policy.json", {"allocation": {"allocation_wall_s": .25}})
                write_json(folder / "rejections.json", [{}] * r.manifest["invalid_candidates"])
            with patch.object(sys, "argv", ["analysis", "--runs", str(runs), "--out", str(out)]):
                main()
                self.assertEqual(read_json(out / "analysis.json")["runs"], 7)
                with (out / "summary.csv").open(encoding="utf-8") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 13 * 8)
                with (out / "overhead.csv").open(encoding="utf-8") as stream:
                    self.assertEqual(next(csv.DictReader(stream))["allocation_wall_s"], "0.25")
                write_json(folder / "rejections.json", [])
                with self.assertRaisesRegex(ValueError, "rejection count"):
                    main()
                write_json(folder / "rejections.json", [{}])
                write_json(folder / "metrics.json", dict(r.metrics, stop_reason="failed"))
                with self.assertRaises(ValueError):
                    main()


if __name__ == "__main__":
    unittest.main()
