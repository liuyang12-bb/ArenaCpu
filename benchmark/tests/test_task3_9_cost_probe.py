"""Physical-slot billing sensitivity, separate from the predeclared 3.9 runs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_9_cost_probe as p


class CostProbe(unittest.TestCase):
    def test_reserve_every_intersection_before_filling(self):
        old = {"x": ["z", "z", "w", ""], "y": ["a", "w"]}
        desired = {"a": ("g", 2, ("x",), 1, 1), "w": ("g", 2, ("x", "y"), 1, 1),
                   "z": ("g", 1, ("x",), 2, 1)}
        layout = {"a": ("g", (("x", 2),)), "w": ("g", (("x", 1), ("y", 1))),
                  "z": ("g", (("x", 1),))}
        table, charged = p.place(old, desired)
        self.assertEqual(table, {"x": ["z", "a", "w", "a"], "y": ["", "w"]})
        self.assertEqual(charged, {"a"})
        self.assertEqual(p.check_slots(old, table, layout), charged)
        self.assertEqual(p.place(old, dict(reversed(desired.items()))), (table, charged))
        table["x"][0], table["x"][1] = "a", "z"
        with self.assertRaisesRegex(ValueError, "Lost retained"):
            p.check_slots(old, table, layout)

    def test_lexical_fill_and_per_job_charge(self):
        table, jobs = p.place({"n": ["", "", "", ""]}, {
            j: ("g", 2, ("n",), 1, 1) for j in ("z", "a")})
        self.assertEqual(table["n"], ["a", "a", "z", "z"])
        self.assertEqual(jobs, {"z", "a"})
        with self.assertRaisesRegex(ValueError, "overflow"):
            p.place(table, {"x": ("g", 8, ("n",), 1, 1)})

    def test_no_repeat_charge_on_quiet_round(self):
        class Stub:
            def plan(self, active, previous, step):
                if step:
                    raise AssertionError("Unexpected replan")
                return {"a": ("g", 1, ("n",), 1, 62.5)}

            def limit(self, job, nodes):
                return 1.
        rows = []
        job = dict(job="a", arrive_round=0, input_iter=590, remaining_iterations=590.,
                   model_key="m", batch=1, changes=0, queue_s=0)
        frozen = p.replay.serve
        result = p.Meter(Stub(), {"n": ("g", 1)}).simulate(
            Stub(), [job], {"m": {"1_g_1_n_1_d": (1., True)}}, 0, rows.append)
        self.assertIs(p.replay.serve, frozen)
        self.assertEqual(result["charge_s"], 10)
        self.assertEqual([r["running"][0]["changed"] for r in rows], [True, False])
        self.assertEqual(job["jct_s"], 600)

    def test_seeded_comparison_zero_wait_has_no_percentage(self):
        samples = {arm: [dict(jct_s=i, queue_s=0, changes=1) for i in range(1,21)]
                   for arm in p.ARMS}
        result = p.compare(3901, samples)
        self.assertEqual(result["retained_p95_jct_s"], 19)
        self.assertIsNone(result["retained_vs_share_mean_queue_s_reduction_pct"])

    def test_before_first_charge_change_service_must_match(self):
        row = dict(round=0, pending=[], running=[dict(job="a", changed=True)])
        changed = dict(row, running=[dict(job="a", changed=False)])
        self.assertEqual(p.first_split([row], [changed]), 0)
        with self.assertRaisesRegex(ValueError, "Diverged"):
            p.first_split([row], [dict(changed, pending=["b"])])


if __name__ == "__main__":
    unittest.main()
