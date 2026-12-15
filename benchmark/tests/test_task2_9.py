import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_9_profiles import CATALOG, make_catalog, read_json
from task2_9_query import query
from task2_9_simulate import Execution, HostModel, advance, assign_classes


class Task29Tests(unittest.TestCase):
    def test_catalog_has_exact_plan_groups_with_explicit_anchors(self):
        catalog = make_catalog()
        self.assertEqual(catalog, json_round_trip(read_json(CATALOG)))
        self.assertEqual(len(catalog["parallel_candidates"]), 147)
        gpu = {(r["model_key"], r["device_key"]): r for r in catalog["optimal"]}
        for row in catalog["parallel_candidates"]:
            self.assertGreaterEqual(len(row["candidates"]), 2)
            anchor = gpu[row["model_key"], row["device_key"]]["samples_per_second"]
            self.assertAlmostEqual(max(c["anchored_samples_per_second"] for c in row["candidates"]), anchor)

    def test_fixed_progress_and_changes_are_incremental(self):
        for time_per_iteration in (.5, 18., 73.):
            remaining = 500.
            for intervals in range(1, 5):
                remaining, debt = advance(remaining, 1 / time_per_iteration, 300, 0)
                self.assertEqual(debt, 0)
                self.assertAlmostEqual(remaining, max(0, 500 - intervals * 300 / time_per_iteration))
        after_first, _ = advance(100, .1, 300, 0)
        after_pause, _ = advance(after_first, 0, 300, 0)
        after_migration, debt = advance(after_pause, .2, 300, 400)
        self.assertEqual((after_first, after_pause, after_migration, debt), (70, 70, 70, 100))
        self.assertEqual(advance(after_migration, .2, 300, debt), (30, 0))

    def test_finishing_a_job_resolves_arena_registry_first(self):
        job = SimpleNamespace(uuid="one", deadline=1000)
        seen = []
        scheduler = SimpleNamespace(running_job_queue=[job], global_timer=300, ddl_satisfied_job_num=0)
        def resolve(job_id):
            self.assertEqual(job_id, "one")
            seen.append("resolved")
            return job
        def end(ready_job):
            seen.append("ended")
            self.assertIs(ready_job, job)
        scheduler.get_job_by_uuid = resolve
        scheduler._end_job = end
        engine = object.__new__(Execution)
        engine.scheduler = scheduler
        engine.interval = 300
        engine.records = {"one": {"remaining_iterations": 15., "rate_iterations_per_s": 1., "debt_s": 40}}
        engine.update()
        self.assertEqual(seen, ["resolved", "ended"])
        self.assertEqual(job.remained_iter_num, 0)
        self.assertEqual(scheduler.ddl_satisfied_job_num, 1)

    def test_shared_resources_have_same_rating_at_equal_allocations(self):
        catalog = read_json(CATALOG)
        prop = HostModel(catalog, "prop", 6, 62.5, "cards")
        share = HostModel(catalog, "share", 6, 62.5, "cards")
        for occupied in range(1, 9):
            totals = [share.node_share(8, occupied, 1) for _ in range(occupied)]
            self.assertAlmostEqual(sum(c for c, _ in totals), 48)
            self.assertAlmostEqual(sum(m for _, m in totals), 500)
        rec = {"template": "cpu_cache_sensitive", "k_samples_per_s": 100, "requested_gpus": 2}
        equal_alloc = [("node_a", 2, 12, 125)]
        self.assertEqual(prop.limit(rec, equal_alloc), share.limit(rec, equal_alloc))
        self.assertEqual(prop.limit(rec, [("node_a", 2, 24, 250)]), 100)
        self.assertLess(prop.limit(rec, equal_alloc), 100)
        with self.assertRaises(ValueError):
            prop.fraction("cpu_sensitive", 6, 32)

    def test_workload_labels_are_nested(self):
        records = {str(i): {"family": "bert" if i % 2 else "moe", "requested_gpus": i % 4 + 1,
                            "reference_seconds": i + 1} for i in range(50)}
        tags = []
        for percent in (20, 50, 80):
            assign_classes(records, percent, 2902)
            tags.append({k: r["template"] for k, r in records.items() if r["template"] != "low_sensitivity"})
        self.assertEqual([len(keys) for keys in tags], [10, 25, 40])
        self.assertTrue(tags[0].items() <= tags[1].items() <= tags[2].items())

    def test_query_keeps_estimates_and_anchors_separate(self):
        catalog = read_json(CATALOG)
        key = "1_a100_1_n_2_d"
        params = (catalog, "bert_1.3B_128", key, key, "cpu_sensitive", 6, 62.5)
        native = query(*params)
        estimated = query(*params, degrees=(1, 2, 1))
        anchored = query(*params, degrees=(1, 2, 1), anchored=True)
        self.assertEqual(native["gpu_source"], "arena_optimal_scalar")
        self.assertEqual(estimated["gpu_source"], "arena_estimate")
        self.assertEqual(anchored["gpu_source"], "semi_synthetic_optimal_anchor")
        self.assertEqual(native["k_samples_per_s"], estimated["k_samples_per_s"])
        self.assertEqual(estimated["k_samples_per_s"], anchored["k_samples_per_s"])
        self.assertEqual(query(*params, degrees=(1, 2, 99))["status"], "not_found")


def json_round_trip(value):
    """Use tuples for the two catalog entries that internally form exact-match keys."""
    for group in value["parallel_candidates"]:
        for row in group["candidates"]:
            row["degrees"] = tuple(row["degrees"])
    for rejected in value["coverage"]["excluded_groups"].values():
        for index, key in enumerate(rejected):
            rejected[index] = tuple(key)
    return value


if __name__ == "__main__":
    unittest.main()
