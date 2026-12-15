"""Equal-label comparisons, pressure cohorts and output isolation."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import read_json
from task3_1_analysis import Run, SOURCES
import task3_5_analysis as analysis
from task3_5_audit import dirname, selection


def fixture(chosen, base=3000):
    batch = []
    for cpu, seed, policy in chosen.cells():
        meta = dict.fromkeys(SOURCES, "pinned")
        start, length = (0, 1440) if chosen.stage == "dev" else (2000, 3716)
        meta.update(trace_type="philly", trace_filename="philly.csv", rounds=length,
                    skip_rounds=start, cpu=cpu, ram=62.5, percent=50, supply=1.1, input_map="cards",
                    overhead="arena", seed=seed, policy=policy, execution_policy="share",
                    wall_seconds=10, swap_exceptions=0, final_state_sha256="checked",
                    invalid_candidates=int(policy == "fixed_ram"))
        adjustment = {"recover": (-300, 0, 300, 600, 1200), "combined": (-600, 0, 300, 300, 1800),
                      "preview": (-300,) * 5}.get(policy, (0,) * 5)
        jobs = {}
        for i, cards in enumerate((1, 2, 4, 8, 16)):
            name, t = f"job_{i}", i * 300
            queue = 0 if policy in ("combined", "preview") or seed == 3302 else 300
            jct = base + adjustment[i]
            jobs[name] = dict(job=name, arrive_round=i, batch=128, model_key="bert", family="bert",
                              input_iter=500, requested_gpus=cards, k_samples_per_s=100,
                              reference_seconds=1800, reference_device_key="1_a100",
                              reference_source="requested_official_exact", template=f"label{seed}",
                              remaining_iterations=0, changes=0, jct_s=jct, queue_s=queue,
                              start_time_s=t + queue, completion_time_s=t + jct)
        stats = dict(rounds=30, stop_reason="drained", submitted=5, completed=5,
                     schedule_total_wall_s=3, gpu_rounds_by_lookup={"exact": 90, "native_fallback": 10})
        batch.append(Run(dirname(cpu, seed, policy), meta, stats, jobs, 0))
    return batch


def pick(rows, scope="all", policy="combined", control="recover"):
    match, = (r for r in rows if (r["scope"], r["policy"], r["control"]) == (scope, policy, control))
    return match


class Task35Analysis(unittest.TestCase):
    def test_controls_ram_ablation_and_common_share_denominator(self):
        chosen = selection("dev")
        tables, audit = analysis.analyze(fixture(chosen), chosen)
        self.assertTrue(audit["selection"]["complete_matrix"])
        self.assertEqual((audit["groups"], len(tables["runs"])), (1, 8))
        self.assertEqual(len(set(analysis.COMPARISONS)), 22)
        self.assertEqual({c for p, c in analysis.COMPARISONS if p == "combined"},
                         set(analysis.POLICIES) - {"combined"})
        rows = tables["pairs"]
        self.assertEqual([pick(rows, k)["jobs"] for k in ("all", "1-4", "8-16", "16")], [5, 3, 2, 1])
        full = pick(rows)
        self.assertEqual((full["vs_share_slower_over_10pct"], full["control_vs_share_slower_over_10pct"],
                          full["slower_reduction_vs_share_pp"]), (20, 40, 20))
        self.assertEqual((full["faster_pct"], full["equal_pct"], full["slower_pct"]), (40, 40, 20))
        self.assertEqual((full["mean_jct_reduction_s"], full["p95_jct_reduction_s"]), (0, -600))
        self.assertEqual((full["mean_queue_reduction_s"], full["mean_run_reduction_s"]), (300, -300))
        self.assertTrue(pick(rows, control="fixed_ram")["extra_rejection"])

    def test_pressure_is_a_request_proxy_excluding_same_round_arrivals(self):
        jobs = {f"j{i}": dict(requested_gpus=16, reference_seconds=600, arrive_round=0,
                              family="bert", template="s", reference_device_key="1_gpu") for i in range(60)}
        jobs["before"] = dict(jobs["j0"], requested_gpus=1, reference_seconds=300)
        jobs["high"] = dict(jobs["before"], arrive_round=1)
        jobs["after"] = dict(jobs["before"], arrive_round=2)
        groups = dict(analysis.scopes(jobs))
        self.assertEqual(groups["1-4_high"], ["high"])
        self.assertEqual(groups["1-4_low"], ["after", "before"])

    def test_subset_and_independent_seed_means(self):
        chosen = selection("main", [3], [3301, 3302], ["preview"])
        runs = fixture(selection("main", [3], [3301], ["preview"]))
        runs += fixture(selection("main", [3], [3302], ["preview"]), base=6000)
        tables, audit = analysis.analyze(runs, chosen)
        self.assertFalse(audit["selection"]["complete_matrix"])
        summary = pick(tables["summary"], policy="preview", control="share")
        self.assertEqual((summary["pairs"], summary["jobs"], summary["jobs_per_seed"]), (2, 10, 5))
        self.assertEqual((summary["mean_jct_gain_pct"], summary["zero_queue_ties"]), (7.5, 1))
        self.assertIsNone(summary["mean_queue_gain_pct"])
        self.assertIsNone(summary["mean_jct_gain_pct_lo95"])
        self.assertEqual(len(tables["overhead"]), 4)
        with self.assertRaisesRegex(ValueError, "Missing cells"):
            analysis.analyze(runs[:4], chosen)

    def test_changed_labels_and_sources_rejected(self):
        chosen = selection("main", [3, 6], [3301], ["preview"])
        runs = fixture(chosen)
        runs[-1].manifest["task35_sha256"] = "other"
        runs[3].manifest["task35_sha256"] = "first"
        with self.assertRaisesRegex(ValueError, "Different code"):
            analysis.analyze(runs, chosen)
        runs = fixture(chosen)
        for r in runs[:4]:
            r.jobs["job_0"]["template"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Label assignments"):
            analysis.analyze(runs, chosen)

    def test_unaudited_preview_cannot_overwrite_final_tables(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            with patch.object(sys, "argv", ["analysis", "--stage", "dev", "--out", directory,
                                             "--unaudited-preview"]), \
                    patch.object(analysis, "load_runs", return_value=fixture(selection("dev"))):
                analysis.main()
            self.assertFalse((folder / "summary.csv").exists())
            self.assertIsNone(read_json(folder / "preview_tables/analysis.json")["execution_audit_sha256"])


if __name__ == "__main__":
    unittest.main()
