"""Compare trial predictions with the unchanged Task 3.2 ActiveHosts executor."""
import copy
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import read_json
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_0_fast import IndexedCRS
from task3_1_policy import Rerank
from task3_2_allocate import ActiveHosts, Planner
from task3_4_policy import placement
from task3_5_preview import Preview, Unrated


def table(first="bbaa", second="----"):
    return IndexedCRS({
        n: {k: dict(type="a100", used_job_id="" if j == "-" else j,
                    status="IDLE" if j == "-" else "USED") for k, j in enumerate(row)}
        for n, row in enumerate((first, second))})


def fixture(base, cpu=3, ram=62.5, move_ram=True):
    host = HostModel(read_json(CATALOG), "share", cpu, ram, "cards")
    pool = {i: NS(gpu_type="a100") for i in base}
    jobs, records = [], {}
    for j in "bac":
        mapping = {n: [s for s, slot in base.get(n).items() if slot["used_job_id"] == j]
                   for n in base.locations(j)}
        alias = "job_" + j
        if mapping:
            jobs.append(NS(uuid=j, alias=alias, model_name=j, batch_size=1,
                           resource_alloc=NS(node_to_gpu_table=mapping),
                           resource_quota=NS(gpu_type="a100")))
        records[j] = dict(job=alias, batch=1, model_key=j, input_iter=1000, remaining_iterations=1000.,
                          reference_seconds=1000., debt_s=0, requested_gpus=2, k_samples_per_s=2.,
                          template=dict(a="cpu_sensitive", b="low_sensitivity", c="cpu_cache_sensitive")[j])
    scheduler = NS(resource_interface=NS(get_crs_table=base.fork, node_pool=pool), verbose=False,
                   running_job_queue=jobs, pending_job_queue=[], submit_init_job_queue=[])
    e = NS(host=host, scheduler=scheduler, records=records, interval=300, exact=set(),
           gpu_time=lambda m, *_: 2.5 if m == "b" else .1,
           tune=lambda k: min(10*k, 40), capacity={n: (4, "node_" + str(n)) for n in base})
    c = Rerank(e, "host_aware", StringIO())
    c.before_round()
    return c, Preview(c, move_ram)


class PreviewTests(unittest.TestCase):
    def test_executor_contract_equivalence(self):
        for case in (("bbaa", "----"), ("aabc", "----"), ("bbcc", "----"),
                     ("bbcc", "ccaa"), ("bbcc", "cc--"), ("ab--", "----"),
                     ("ba--", "c---"), ("a---", "----")):
            for cpu, ram, move in ((3, 62.5, True), (6, 62.5, True), (12, 93.75, True), (12, 93.75, False)):
                with self.subTest(placement=case, cpu=cpu, ram=ram, move=move):
                    state = table(*case)
                    c, p = fixture(state, cpu, ram, move)
                    engine = c.engine
                    active = ActiveHosts(engine, move)
                    snapshot = copy.deepcopy((engine.records, dict(state)))
                    predictions = {j: p.placement(j, state) for j in state.positions}
                    self.assertEqual(snapshot, (engine.records, dict(state)))
                    self.assertFalse(engine.host.lookups)
                    self.assertFalse(active.contracts)
                    active.allocate()
                    for j, pred in predictions.items():
                        shared = p.placement(j, state, shared=True)
                        self.assertEqual(shared, placement(c, j, state))
                        actual = list(shared["nodes"])
                        ceiling = engine.host.limit(engine.records[j], actual)
                        self.assertEqual(pred["nodes"], actual)
                        self.assertEqual(pred["host_rate"], ceiling)
                        self.assertEqual(pred["rate"], min(pred["gpu_rate"], ceiling))
                        self.assertLessEqual(pred["rate"], pred["cpu_only_ceiling"] + 1e-10)

    def test_per_instance_cache_and_recompute_after_slot_changes(self):
        state = table()
        c, p = fixture(state)
        original_cache = Planner.solve.cache_info()
        self.assertEqual(p.allocate(state, "a"), [("node_0", 2, 10, 125.)])
        self.assertEqual(p.allocate(state, "b"), [("node_0", 2, 2, 125.)])
        self.assertEqual(p.allocate(state, "a", shared=True), [("node_0", 2, 6, 125.)])
        self.assertEqual(p.stats()["solve_requests"], 2)
        self.assertEqual(p.stats()["solves"], 1)
        self.assertEqual(Planner.solve.cache_info(), original_cache)
        self.assertEqual(p.node_plan(state, 1), {})
        for gpu in (0, 1):
            state[0][gpu]["used_job_id"] = ""
            state[0][gpu]["status"] = "IDLE"
        self.assertEqual(p.allocate(state, "a"), [("node_0", 2, 12, 250.)])
        self.assertEqual(p.node_plan(state, 0), {"a": (12., 250.)})
        self.assertEqual(p.stats()["solves"], 1)
        self.assertEqual(p.allocate(state, "b"), [])
        self.assertEqual(p.progress("b", state), 0.)
        self.assertFalse(c.engine.host.lookups)
        json.dumps(p.stats(), allow_nan=False)

    def test_alias_order_distinguishes_solver_ties(self):
        state = table("bbaa")
        c, p = fixture(state)
        seen = []
        original = p._solve

        def solve(capacity, specs):
            seen.append(specs)
            return original(capacity, specs)

        p._solve = solve
        p.allocate(state, "a")
        self.assertEqual([x[1] for x in seen[0]], ["cpu_sensitive", "low_sensitivity"])

    def test_full_job_on_another_node_disables_local_plan_and_adds_peer(self):
        old, candidate = table("bbaa", "bb--"), table()
        c, p = fixture(old)
        self.assertEqual(p.node_plan(old, 0), {"a": (6., 125.), "b": (6., 125.)})
        self.assertEqual(p.node_plan(candidate, 0), {"a": (10, 125.), "b": (2, 125.)})
        self.assertEqual(old.get(0), candidate.get(0))
        score, delta = p.evaluate("b", old, candidate, {})
        self.assertGreater(delta["a"], 0)
        self.assertEqual(score, sum(delta.values()))
        self.assertEqual(p.stats()["extra_neighbors"], 1)
        back, delta_back = p.evaluate("b", candidate, old, {})
        self.assertEqual(back, -score)
        self.assertEqual(delta_back["a"], -delta["a"])
        self.assertEqual(p.stats()["extra_neighbors"], 2)

    def test_progress_with_remaining_work_debt_and_migration(self):
        state = table()
        c, p = fixture(state)
        rec = c.engine.records["a"]
        rec["debt_s"] = 40
        for trial in [state, table("aabb")]:
            self.assertEqual(c.progress("a", trial), p.progress("a", trial, shared=True))
        self.assertAlmostEqual(p.progress("a", state), 260 * 2 * .6375)
        self.assertAlmostEqual(p.progress("a", table("aabb")), 280 * 2 * .6375)
        rec["remaining_iterations"] = 23.5
        self.assertEqual(p.progress("a", state), 23.5)

    def test_unsupported_peer_does_not_supply_fictitious_rate(self):
        state = table()
        c, p = fixture(state)
        c.engine.gpu_time = lambda j, *_: 1e9 if j == "b" else .1
        self.assertIsNone(p.progress("a", state))
        self.assertIsNone(p.evaluate("a", state, table("aabb"), {}))
        with self.assertRaises(Unrated):
            p.placement("a", state)
        self.assertGreater(p.progress("a", state, shared=True), 0)
        with self.assertRaises(ValueError):
            p.placement("a", table("----"))


if __name__ == "__main__":
    unittest.main()
