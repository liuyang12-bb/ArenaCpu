"""Synthetic host contracts and deliberately corrupted execution rows."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_2_audit import HostAudit, phase
from task3_1_audit import audit_rows


CATALOG = dict(cpu_per_gpu=[1, 2, 3, 4, 6], ram_gb_per_gpu=[62.5, 125],
               templates=dict(pipe=dict(fractions=[[.1, .1], [.4, .4], [.5, .5], [.6, .8], [.7, 1.]])))
NODES = {"left": ("gpu", 2), "right": ("gpu", 2)}
RATES = {"model": {"1_gpu_1_n_1_d": (12., True), "2_gpu_2_n_1_d": (20., False)}}


def fixture(policy="joint", rounds=1440):
    manifest = dict(policy=policy, cpu=3, ram=93.75, rounds=rounds, input_map="cards")
    jobs = {name: dict(template="pipe", k_samples_per_s=10., requested_gpus=1,
                       input_iter=100, batch=1, reference_seconds=10., model_key="model")
            for name in ("worker", "peer")}
    run = NS(manifest=manifest, jobs=jobs)
    return run, HostAudit(run, NODES, CATALOG, RATES)


def job(name, nodes, rate):
    return dict(job=name, gpu="gpu", nodes=nodes, gpu_samples_per_s=12. if len(nodes) == 1 else 20.,
                effective_samples_per_s=rate, evidence="exact" if len(nodes) == 1 else "native_fallback")


def pair():
    return dict(round=1000, running=[job("worker", [["left", 1, 4, 125.]], 8.),
                                    job("peer", [["left", 1, 2, 62.5]], 4.)])


class TestHostAudit(unittest.TestCase):
    def test_ram_effect_at_fixed_cpu_and_equal_share_floor(self):
        _, host = fixture()
        host.observe(pair())
        scopes = host.summary()
        self.assertEqual(scopes["all"], scopes["busy"])
        self.assertIsNone(scopes["drain"]["min_speed_ratio"])
        stats = scopes["busy"]
        self.assertEqual(stats["multi_job_node_rounds"], 1)
        self.assertEqual(stats["ram_changed_job_rounds"], 2)
        self.assertEqual(stats["cpu_changed_job_rounds"], 2)
        self.assertEqual(stats["slower_job_rounds"], 1)
        self.assertEqual(stats["ram_gain_job_rounds"], 1)
        self.assertEqual(stats["ram_gain_and_faster_job_rounds"], 1)
        self.assertEqual(stats["ram_loss_job_rounds"], 0)
        self.assertEqual(stats["ram_gb_above_share"], 31.25)
        self.assertAlmostEqual(stats["normalized_rate_gain_pct"], 20.)
        self.assertAlmostEqual(stats["normalized_ram_delta"], .2)
        self.assertEqual(stats["min_speed_ratio"], .8)

    def test_cpu_only_and_unmodified_controls(self):
        row = pair()
        for policy in ("host_rank", "queue_only", "cpu_only", "retry_only"):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "Forbidden"):
                fixture(policy)[1].observe(row)
        for user in row["running"]:
            user["nodes"][0][3] = 93.75
        row["running"][0]["effective_samples_per_s"] = 6.
        _, host = fixture("cpu_only")
        host.observe(row)
        self.assertEqual(host.summary()["all"]["normalized_ram_delta"], 0)

    def test_distributed_job_uses_slowest_node(self):
        _, host = fixture("host_rank")
        # The first node is half occupied, while a peer shares the other.
        row = dict(round=1, running=[
            job("worker", [["left", 1, 6., 187.5], ["right", 1, 3., 93.75]], 10.),
            job("peer", [["right", 1, 3., 93.75]], 5.)])
        host.observe(row)
        self.assertEqual(host.summary()["all"]["normalized_rate_gain_pct"], 0.)
        row["running"][0]["effective_samples_per_s"] = 20.
        with self.assertRaisesRegex(ValueError, "throughput"):
            host.observe(row)

    def test_per_node_budget_and_rate_corruption(self):
        for position, value in ((1, 2), (2, 6), (3, 187.5)):
            row = pair()
            row["running"][0]["nodes"][0][position] = value
            with self.subTest(position=position), self.assertRaisesRegex(ValueError, "budget"):
                fixture()[1].observe(row)
        for key, value in (("evidence", "native_fallback"), ("gpu_samples_per_s", 11.),
                           ("effective_samples_per_s", 7.)):
            row = pair()
            row["running"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Inconsistent"):
                fixture()[1].observe(row)

    def test_distributed_peer_disallows_reassignment(self):
        row = dict(round=1, running=[
            job("peer", [["right", 1, 2., 93.75]], 4.),
            job("worker", [["left", 1, 6., 187.5], ["right", 1, 3., 93.75]], 10.)])
        with self.assertRaisesRegex(ValueError, "distributed"):
            fixture("joint_retry")[1].observe(row)

    def test_invalid_grid_and_underprovisioned_peer(self):
        for c, m, error in [(1, 62.5, "80%"), (2.5, 62.5, "grid"), (2, 30., "below measured")]:
            row = pair()
            row["running"][1]["nodes"][0][2:] = [c, m]
            row["running"][0]["nodes"][0][2] = 3.
            row["running"][0]["effective_samples_per_s"] = 5.
            with self.subTest(c=c, m=m), self.assertRaisesRegex(ValueError, error):
                fixture()[1].observe(row)

    def test_phase_boundaries_and_streamed_accounting(self):
        self.assertEqual([phase(i, 1440) for i in [0, 240, 959, 960, 1439, 1440]],
                         ["early", "middle", "middle", "busy", "busy", "drain"])
        self.assertEqual(phase(240, 240), "drain")
        run, host = fixture(rounds=1)
        run.origin = 0
        run.metrics = dict(rounds=2, gpu_rounds_by_lookup={"exact": 2})
        for rec in run.jobs.values():
            rec.update(arrive_round=0, changes=1, jct_s=300, queue_s=0, completion_time_s=300)
        row = pair()
        row.update(round=0, pending=[], interval_start_s=0)
        for entry in row["running"]:
            entry.update(remaining_iterations=100., changed=True)
        final = dict(round=1, running=[], pending=[], interval_start_s=300)
        ledger = audit_rows(run, host.verify(iter((row, final))))
        self.assertEqual(ledger["active_job_rounds"], 2)
        self.assertEqual(host.summary()["drain"]["rounds"], 1)


if __name__ == "__main__":
    unittest.main()
