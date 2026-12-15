"""Exercise actual solver, feedback, costs and signed resource contracts."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_9_simulate import HostModel
import task3_8_audit as audit
import task3_8_run as run
from task3_8_validation import Staged
try:
    from task3_8_plan import Planner, device
except ModuleNotFoundError as exc:
    if exc.name != "scipy":
        raise
    raise unittest.SkipTest("Run Task 3.8 LP tests in the Arena simulation environment") from exc


NODES = {"n1": ("a", 2), "n2": ("a", 2), "n3": ("b", 2)}
RATES = {"model": {"1_a_1_n_1_d": [1., True], "1_b_1_n_1_d": [2., True],
                   "1_a_1_n_2_d": [1.8, True], "1_b_1_n_2_d": [3., True],
                   "2_a_2_n_2_d": [3.5, False]}}
CURVE = dict(cpu_per_gpu=[1, 2, 4], ram_gb_per_gpu=[62.5, 125.],
             templates=dict(cpu=dict(fractions=[[.25, .25],[.5, .6],[.75, 1.]])))


def record(n, work=600):
    return dict(job=str(n), batch=1, input_iter=work, model_key="model", requested_gpus=1,
        k_samples_per_s=2., template="cpu", remaining_iterations=work, changes=0,
        queue_s=0, reference_device_key="1_a_1_n_1_d", arrive_round=0)


def host():
    return HostModel(CURVE, "share", 2, 62.5, "cards")


class Plan38(unittest.TestCase):
    def test_unknown_shape(self):
        self.assertEqual(device("a", 4, 2), "2_a_2_n_2_d")
        with self.assertRaises(ValueError):
            device("a", 3, 2)

    def test_quota_change_is_free_but_migration_costs_time(self):
        row = record(0, 3000)
        loc = ("a", 1, ("n1",), 2., 62.5)
        self.assertEqual(run.serve(row, loc, None, 0, host(), RATES)[1], 10)
        self.assertEqual(run.serve(row, loc, loc[:3]+(1, 125.), 300, host(), RATES)[1], 0)
        self.assertEqual(run.serve(row, loc, ("a", 1, ("n2",), 2., 62.5), 600, host(), RATES)[1], 10)
        self.assertEqual(row["changes"], 2)
        self.assertEqual(row["remaining_iterations"], 2120)

    def test_policy_restrictions_and_lookup(self):
        for policy in run.matrix.POLICIES:
            options, _ = Planner(NODES, RATES, CURVE, 2, policy).choices(record(0))
            self.assertTrue(all(device(o.gpu,o.cards,2) in RATES["model"] for o in options))
            self.assertEqual(any(o.cards>1 for o in options), policy!="fixed_width")
            self.assertEqual(any(o.gpu=="b" for o in options), policy!="fixed_type")
            if policy in ("fixed_ram", "shared", "gpu"):
                self.assertTrue(all(o.mem==1 for o in options))

    def test_replay_all_arms_with_independent_audit(self):
        for policy in (*run.matrix.POLICIES, "staged", "staged_cpu"):
            with self.subTest(arm=policy):
                jobs = [record(i, (i+1)*145) for i in range(10)]
                jobs[-1]["arrive_round"] = 2
                params = NODES, RATES, CURVE, 2
                planner = (Staged(Planner,*params,policy=="staged") if policy.startswith("staged")
                           else Planner(*params,policy))
                rows = []
                result = run.simulate(planner, host(), jobs, RATES, 230, rows.append)
                self.assertGreater(result["mean_queue_s"], 0)
                self.assertTrue(all("9" not in r["pending"]+[j["job"] for j in r["running"]] for r in rows[:2]))
                check = audit.ledger(rows, {r["job"]: r for r in jobs}, 230, NODES, RATES, CURVE, 2, policy)
                audit.check_metrics(result, {r["job"]:r for r in jobs}, check)
                self.assertEqual(check["solves"],planner.stats["solves"])

    def test_release_admits_waiter_and_round_clock(self):
        jobs = [record(1,1), record(2,1)]
        nodes = dict(n1=("a",1))
        planner = Planner(nodes, RATES, CURVE, 2, "joint")
        result = run.simulate(planner, host(), jobs, RATES, 7100, lambda r: None)
        self.assertEqual(sorted(j["jct_s"] for j in jobs), [300,600])
        self.assertEqual(result["mean_queue_s"],150)
        self.assertEqual(result["charge_s"],20)


if __name__ == "__main__":
    unittest.main()
