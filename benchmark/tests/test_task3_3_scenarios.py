from collections import Counter
from decimal import Decimal
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from test_task3_3_analysis import fixture
from task3_3_scenarios import breakdown, pressure_levels, seed_rows, summarize
from task3_3_robustness import subsets
from task3_3_small import transform
from task3_3_small_analysis import check_stream
from task3_3_small_audit import capacity_rows
from task3_3_retry_cost import times
from task3_3_small_checked import double_check


def rows(seed, gain, no_queue=False):
    runs = {r.manifest["policy"]: r for r in fixture(seed=seed, gain=gain, no_queue=no_queue)}
    for run in runs.values():
        for i, rec in enumerate(run.jobs.values()):
            rec["requested_gpus"] = 4 if i < 5 else 8
    return [r for r in seed_rows("philly", runs) if r["control"] == "share"]


class ScenarioTests(unittest.TestCase):
    def test_pressure_excludes_same_round_and_finished_requests(self):
        def job(t, cards, seconds):
            return dict(arrive_round=t, requested_gpus=cards, reference_seconds=seconds)
        jobs = {"a": job(0, 640, 900), "b": job(1, 320, 600), "c": job(1, 1, 100),
                "d": job(2, 1, 300), "e": job(3, 1, 300)}
        self.assertEqual(pressure_levels(jobs),
                         dict(a="low", b="medium", c="medium", d="high", e="low"))

    def test_reconcile_job_count_and_time_by_factor(self):
        pairs = rows(3301, 300)
        for factor in {r["factor"] for r in pairs}:
            group = [r for r in pairs if r["factor"] == factor]
            self.assertEqual(sum(r["jobs"] for r in group), 8)
            self.assertEqual(sum(r["total_jct_saved_s"] for r in group), 8 * 300)
            self.assertEqual(sum(r["total_queue_saved_s"] for r in group), 8 * 300)

    def test_six_cells_partition_without_conditioning_on_wait(self):
        runs = {r.manifest["policy"]: r for r in fixture(rounds=8)}
        for run in runs.values():
            for j in run.jobs.values():
                j["requested_gpus"] = 8 if j["arrive_round"] % 2 else 4
        data = list(seed_rows("philly", runs, cross=True))
        group = [r for r in data if r["factor"] == "request_pressure" and r["control"] == "share"]
        self.assertEqual({r["level"] for r in group}, {"1-4_low", "8-16_low"})
        self.assertEqual(sum(r["jobs"] for r in group), 8)

    def test_resume_wait_in_diagnostic_cost(self):
        run = fixture()[0]
        run.jobs["job_0"]["queue_s"] += 300
        result = times(run, ["job_0"])
        self.assertEqual(result["resume"], 300)
        self.assertEqual(result["initial"] + result["resume"] + result["run"], result["jct"])

    def test_seed_means_and_undefined_queue_percentage(self):
        data = rows(3301, 300) + rows(3302, -600, no_queue=True)
        row = next(r for r in summarize(data) if r["level"] == "1-4")
        self.assertEqual((row["mean_jobs"], row["pairs"], row["mean_jct_wins"]), (5, 2, 1))
        self.assertAlmostEqual(row["mean_jct_gain_pct"], -100 / 12)
        self.assertIsNone(row["mean_queue_gain_pct"])
        self.assertEqual((row["queue_wins"], row["queue_ties"], row["all_three_wins"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            list(summarize(data + data))

    def test_mismatch_rejected(self):
        runs = {r.manifest["policy"]: r for r in fixture()}
        runs["share"].jobs["job_1"]["template"] = "low_sensitivity"
        with self.assertRaises(ValueError):
            list(seed_rows("philly", runs))

    def test_steps_use_one_denominator_and_preserve_negative_contributions(self):
        runs = {r.manifest["policy"]: r for r in fixture()}
        for j in runs["host_rank"].jobs.values():
            j["jct_s"] = 1350
            j["completion_time_s"] -= 450
        data = [r for r in seed_rows("philly", runs) if r["factor"] == "all"]
        row, = breakdown(data, ("factor",))
        self.assertEqual((row["rank_jct_pp"], row["retry_jct_pp"]), (25, -25))
        self.assertAlmostEqual(row["allocate_jct_pp"], 100 / 6)
        self.assertEqual(row["total_queue_s"], 300)
        with self.assertRaises(ValueError):
            list(breakdown(data[:-1], ("factor",)))

    def test_robustness_checks_are_separate_not_cumulative(self):
        jobs = fixture()[0].jobs
        jobs["job_1"]["reference_source"] = "requested_native_fallback"
        sets = dict(subsets(jobs, sorted(jobs)))
        self.assertIn("job_1", sets["trim_longest_1pct"])
        self.assertIn("job_0", sets["exact_request"])
        self.assertNotIn("job_1", sets["exact_request"])
        self.assertNotIn("job_0", sets["trim_longest_1pct"])

    def test_derived_trace_preserves_order_work_and_deadline_slack(self):
        raw = [dict(job_id=str(i), num_gpu=str(n), submission_time=str(t), deadline=str(t + 11) + ".35",
                    num_iteration="109") for i, (n, t) in enumerate([(8, 1), (2, 10), (1, 1210), (4, 1211)])]
        new = list(transform(raw, 4))
        self.assertEqual([v["job_id"] for v in new], ["1", "2", "3"])
        self.assertEqual([int(v["submission_time"]) for v in new], [10, 310, 311])
        self.assertTrue(all(Decimal(r["deadline"]) - int(r["submission_time"]) == Decimal("11.35")
                            and r["num_iteration"] == "109" for r in new))
        self.assertEqual(list(transform(raw, 1)), raw[1:])

    def test_compression_keeps_labels_and_round_mapping(self):
        a, b = fixture()[0], fixture()[0]
        for j in b.jobs.values():
            j["arrive_round"] //= 4
        check_stream(a, b, 4)
        b.jobs["job_7"]["input_iter"] += 1
        with self.assertRaises(ValueError):
            check_stream(a, b, 4)

    def test_320_card_saturation(self):
        full = Counter()
        record = {"round": 0, "running": [{"nodes": [["node", 320, 0, 0]]}]}
        list(capacity_rows([record], 2, full))
        self.assertEqual(full["early"], 1)
        record["running"][0]["nodes"][0][1] += 1
        with self.assertRaises(ValueError):
            list(capacity_rows([record], 2, full))

    def test_repeated_invalid_operations_and_recovery(self):
        # Mimic the pinned scheduler's handling of a second invalid operation.
        def original(ops):
            invalid = set()
            for _, (job, valid) in ops:
                if not valid and job not in invalid:
                    invalid.add(job)
                else:
                    invalid.discard(job)
            return not invalid

        log = []
        bad = ("shrinked", ("one", False))
        other = ("shrinked", ("two", True))
        fixed = ("hardware_type_changed", ("one", True))
        self.assertFalse(double_check(original, [bad], log.append))
        self.assertTrue(double_check(original, [bad, other, fixed], log.append))
        self.assertTrue(original([bad, bad, other]))
        self.assertFalse(double_check(original, [bad, bad, other], log.append))
        self.assertEqual(log, [[bad, bad, other]])


if __name__ == "__main__":
    unittest.main()
