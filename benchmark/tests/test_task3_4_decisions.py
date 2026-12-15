"""Small in-memory event streams. No execution rounds or simulator needed."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_4_decisions as audit


NODES = {"n": ("gpu", 2)}
RATES = {"model": {"1_gpu_1_n_1_d": (10., True), "1_gpu_1_n_2_d": (20., True)}}
CATALOG = dict(cpu_per_gpu=[3, 6], ram_gb_per_gpu=[62.5], templates={"t": {"fractions": [[.5], [1.]]}})
JOB = dict(batch=10, input_iter=10000, requested_gpus=2, reference_seconds=5000., k_samples_per_s=20.,
           template="t", model_key="model", reference_device_key="1_gpu_1_n_2_d",
           arrive_round=0, completion_time_s=12000)


def plan(n):
    return dict(gpu="gpu", cards=n, nodes=[["n", n, 3 * n, 62.5 * n]], gpu_rate=n * 10.,
                host_rate=n * 5., rate=n * 5., cpu_only_ceiling=10., tune_s=10 * n)


def inputs():
    base = dict(job="j", requested=2, remaining_iterations=10000)
    fail = dict(base, kind="failed", round=0, restart=False, first=True, pending=0, current=2,
                reference="1_gpu_1_n_2_d")
    f = dict(wait_s=300, restore_s=1200, early_samples=5950, low_finish_s=20010, wait_finish_s=10320,
             switch_finish_s=10625, shrink_finish_s=10625, small_charge_s=10, full_charge_s=20,
             current_free=1, pending_cards=0, other_shortfall=0, visible_releases=2)
    offer = dict(base, kind="offer", round=0, restart=False, age_rounds=0, target_rate=10., after=plan(1),
                 forecast=f, prefer_wait=True, accepted=True)
    admission = dict(round=0, job="j", restart=False, requested=2, current=2, tried=1, layout=[1],
                     allocated=1, gpu="gpu", budget_in=4, budget_out=3)
    option = dict(base, kind="option", round=1, step=5, target_rate=10., credit_s=8., pending=0,
                  own_s=4., net_s=2., peer_loss_s=2., bonus_s=2., applied_s=2., before=plan(1),
                  after=plan(2), previous=False, selected=True, original_pick="k", final_pick="j")
    decision = dict(kind="upgrade", round=1, arena=0, selected=1, nodes=[["n", 2]],
                    candidates=[["k", 7, 3.], ["j", 1, 4.]])
    return fail, offer, admission, option, decision


def stream(events, accepted, policy, stats):
    run = NS(manifest={"policy": policy}, jobs={"j": JOB}, origin=0, metrics={"rounds": 42})
    host = audit.HostModel(CATALOG, "share", 3, 62.5, "cards")
    return audit.events(run, events, iter(accepted), host, NODES, RATES, stats)


class TestDecisions(unittest.TestCase):
    def test_paths_veto_and_finished_before_upgrade(self):
        fail, offer, admission, *_ = inputs()
        offer["accepted"] = False
        stats = Counter()
        self.assertEqual(stream([fail, offer], [], "combined", stats), ({}, []))
        self.assertEqual(stats["veto"], 1)
        with self.assertRaisesRegex(ValueError, "Unexpected admission"):
            stream([fail, offer], [admission], "admit", Counter())
        offer.update(remaining_iterations=2, accepted=True, prefer_wait=False)
        f = offer["forecast"]
        f.update(early_samples=20, switch_finish_s=14, low_finish_s=14, shrink_finish_s=14, wait_finish_s=322)
        self.assertFalse(audit.check_path(offer, JOB, "combined"))
        f["switch_finish_s"] += 20
        with self.assertRaisesRegex(ValueError, "switch_finish_s"):
            audit.check_path(offer, JOB, "combined")

    def test_restart_is_not_vetoed(self):
        _, offer, *_ = inputs()
        offer.update(restart=True, prefer_wait=False, forecast=None)
        self.assertFalse(audit.check_path(offer, JOB, "admit"))
        offer["accepted"] = False
        with self.assertRaisesRegex(ValueError, "admission"):
            audit.check_path(offer, JOB, "admit")

    def test_tracked_candidate_beats_untracked_job(self):
        fail, offer, admission, option, decision = inputs()
        stats = Counter()
        admitted, rows = stream([fail, offer, option], [admission], "recover", stats)
        policy = dict(upgrade_steps=6, upgrade_with_options=1, upgrade_candidates=2,
                      intervention=dict(option=1, changed_steps=1, failed=1, offer=1),
                      retry=dict(attempts=1, accepted_arrivals=1))
        audit.reconcile([decision], rows, admitted, policy, stats)
        audit.verify_counts(policy, stats)
        self.assertEqual((stats["paired_own_steps"], stats["changed_steps"], stats["net_delta_s"]), (0, 1, -1))
        self.assertEqual(stats["selected_cpu_headroom_speedup"], 1)
        self.assertEqual(stats["selected_peer_loss_s"], 2.)
        with self.assertRaisesRegex(ValueError, "Missing"):
            audit.reconcile([decision], [], admitted, policy, Counter())
        policy["retry"]["attempts"] = 2
        with self.assertRaisesRegex(ValueError, "attempts"):
            audit.verify_counts(policy, stats)

    def test_both_winners_tracked(self):
        *_, option, decision = inputs()
        old = dict(option, job="k", selected=False, previous=True, net_s=3., own_s=3.,
                   peer_loss_s=0., bonus_s=0., applied_s=0., credit_s=0.)
        stats = Counter()
        audit.check_step(decision, {0: old, 1: option}, stats)
        self.assertEqual(stats["paired_own_steps"], 1)
        self.assertEqual(stats["own_delta_s"], 1.)
        self.assertEqual(stats["paired_peer_loss_delta_s"], 2.)
        decision["selected"] = 0
        with self.assertRaisesRegex(ValueError, "weighted winner"):
            audit.check_step(decision, {0: old, 1: option}, Counter())

    def test_no_speedup_or_net_loss_never_get_a_bonus(self):
        *_, option, _ = inputs()
        stats = Counter()
        option.update(after=plan(1), bonus_s=0., applied_s=0.)
        audit.check_option(option, "combined", stats)
        self.assertEqual(stats["cpu_headroom_no_speedup"], 1)
        option.update(after=plan(2), net_s=-1., peer_loss_s=5.)
        audit.check_option(option, "recover", stats)
        option.update(bonus_s=1.)
        with self.assertRaisesRegex(ValueError, "bonus"):
            audit.check_option(option, "recover", Counter())

    def test_bad_cpu_or_layout_and_unauthorized_upgrade(self):
        fail, offer, admission, option, _ = inputs()
        for k in ("cpu_only_ceiling", "host_rate", "gpu_rate", "cards"):
            bad = deepcopy(option)
            bad["before"][k] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                stream([fail, offer, bad], [admission], "recover", Counter())
        option["pending"] = 1
        with self.assertRaisesRegex(ValueError, "queue"):
            audit.check_option(option, "recover", Counter())


if __name__ == "__main__":
    unittest.main()
