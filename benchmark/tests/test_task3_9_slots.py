"""Independent hardware-slot and timing tests for instrumented Arena replays."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import task3_9_slots as slots


NODES = {"n": ("a10", 2)}
LIMITS = dict(local_eta=256, global_eta=4096, upgrades=10, restarts=100, tune=[10, 20, 40, 40, 40])


def phase(name, **counts):
    return dict(name=name, counts=counts)


def decision(t, before, after, changed, arrival=True, release=False):
    phases = []
    swap = phase(slots.SWAP, commits=1)
    if release:
        phases += [phase(slots.INTRO), phase(slots.RESTART)]
        if arrival:
            phases.append(swap)
    if arrival:
        counts = dict(resets=1, searches=1, commits=1)
        if t == 1:
            # An unsuccessful trial used the full local cap, another candidate won.
            counts.update(searches=2, iterations=256, peak_iterations=256, peak_pass_debit=0)
        phases.append(phase(slots.FIT, **counts))
    up = dict(resets=1) if any(after) else {}
    phases += [phase(slots.UPGRADE, **up), swap]
    return dict(round=t, before={"n": before}, after={"n": after}, changed=changed,
                limits=dict(LIMITS), phases=phases)


def job(j, start, end, work, changes):
    return dict(job=j, arrive_round=start, start_time_s=start*300, completion_time_s=end*300,
                jct_s=(end-start)*300, queue_s=0, changes=changes, debt_s=0,
                remaining_iterations=0, batch=32, input_iter=work)


def running(j, cards, work, charged):
    return dict(job=j, gpu="a10", nodes=[["n", cards, 6, 62.5]], effective_samples_per_s=32,
                remaining_iterations=work, changed=charged)


class SlotAudit(unittest.TestCase):
    def setUp(self):
        self.run = dict(rounds=3, fast_quiet=True, overhead="arena", quiet_rounds=1, swap_exceptions=0)
        self.jobs = [job("a", 0, 4, 1000, 2), job("b", 1, 2, 80, 1), job("c", 2, 4, 500, 1)]
        self.trace = [decision(0, ["", ""], ["a", "a"], ["a"]),
                      decision(1, ["a", "a"], ["a", "b"], ["b"]),
                      decision(2, ["a", "b"], ["c", "a"], ["a", "c"], release=True),
                      decision(4, ["c", "a"], ["", ""], [], arrival=False, release=True)]
        entries = [[running("a", 2, 1000, True)],
                   [running("a", 1, 720, False), running("b", 1, 80, True)],
                   [running("a", 1, 420, True), running("c", 1, 500, True)],
                   [running("a", 1, 130, False), running("c", 1, 210, False)], []]
        self.rows = [dict(round=t, interval_start_s=t*300, pending=[], running=items)
                     for t, items in enumerate(entries)]

    def audit(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for key, obj in (("run", self.run), ("jobs", self.jobs)):
                (path / (key + ".json")).write_text(json.dumps(obj), encoding="utf8")
            for key, records in (("rounds", self.rows), ("slots", self.trace)):
                with gzip.open(path / (key + ".jsonl.gz"), "wt", encoding="utf8") as stream:
                    for row in records:
                        print(json.dumps(row), file=stream)
            return slots.verify_slots(path, NODES)

    def test_free_shrink_same_node_swap_and_final_charge(self):
        result = self.audit()
        self.assertTrue(all(type(x) is int for x in result.values()))
        expected = dict(slot_charges=4, slot_startups=3, slot_reconfigs=1, slot_charge_s=50,
                        slot_startup_s=40, slot_reconfig_s=10, slot_same_layout_charges=1,
                        slot_same_layout_charge_s=10, slot_uncharged_shrink_waiver_s=10,
                        slot_uncharged_shrinks=1, slot_final_round_charges=1, slot_quiet_rounds=1,
                        slot_decisions=4, slot_job_rounds=7, slot_gpu_rounds=8, peak_iterations=256)
        self.assertEqual({k: result[k] for k in expected}, expected)

    def test_continuity_over_quiet_round_checks_exact_slot_ids(self):
        self.trace[-1]["before"]["n"].reverse()
        with self.assertRaisesRegex(ValueError, "slot continuity"):
            self.audit()

    def test_changed_is_not_a_node_count_difference(self):
        self.trace[2]["changed"] = ["c"]
        self.rows[2]["running"][0]["changed"] = False
        with self.assertRaisesRegex(ValueError, "slot delta"):
            self.audit()

    def test_recorder_and_billing_must_agree(self):
        self.rows[1]["running"][1]["changed"] = False
        with self.assertRaisesRegex(ValueError, "executor charge flag"):
            self.audit()

    def test_even_matching_flags_and_counts_require_correct_progress(self):
        self.trace[2]["after"]["n"].reverse()
        self.trace[-1]["before"]["n"].reverse()
        self.trace[2]["changed"] = ["c"]
        self.rows[2]["running"][0]["changed"] = False
        self.jobs[0]["changes"] = 1
        with self.assertRaisesRegex(ValueError, "progress"):
            self.audit()

    def test_job_counter_includes_initial_charge(self):
        self.jobs[0]["changes"] = 1
        with self.assertRaisesRegex(ValueError, "job ledger"):
            self.audit()

    def test_resource_mismatch_without_changed_difference(self):
        self.rows[0]["running"][0]["nodes"][0][1] = 1
        with self.assertRaisesRegex(ValueError, "physical placement"):
            self.audit()

    def test_missing_terminal_event(self):
        self.trace.pop()
        with self.assertRaisesRegex(ValueError, "missing slot decision"):
            self.audit()

    def test_search_bounds_and_reset_points(self):
        for phase_index, counters in [(0, dict(peak_iterations=257, iterations=257)),
                                      (0, dict(peak_pass_debit=4097, iterations=4352, searches=17)),
                                      (0, dict(resets=2)), (1, dict(commits=11, searches=11))]:
            with self.subTest(counters=counters):
                self.trace[1] = decision(1, ["a", "a"], ["a", "b"], ["b"])
                self.trace[1]["phases"][phase_index]["counts"].update(counters)
                with self.assertRaises(ValueError):
                    self.audit()

    def test_same_pass_suspension_restart_and_trial_cap(self):
        d = decision(3, [], [], [], arrival=False, release=True)
        d["phases"][2]["counts"] = dict(resets=1)
        d["phases"][1]["counts"] = dict(commits=2, searches=2, resets=2)
        stats = Counter()
        slots.phases(d, set(), {"end"}, {"q"}, {"q", "resume"}, set(), set(), stats, "")
        self.assertEqual(stats["slot_same_round_restarts"], 1)
        d["phases"][1]["counts"] = dict(commits=101, searches=101, resets=101)
        large = set(range(101))
        with self.assertRaisesRegex(ValueError, "restart budget"):
            slots.phases(d, set(), {"end"}, large, large, set(), set(), Counter(), "")

    def test_first_start_from_queue_and_resume_have_different_histories(self):
        self.run.update(rounds=1, quiet_rounds=0)
        a, b, c = job("a", 0, 2, 200, 1), job("b", 0, 3, 500, 2), job("c", 0, 1, 80, 1)
        a.update(start_time_s=300, queue_s=300)
        b.update(queue_s=300)
        self.jobs = [a, b, c]
        self.trace = [decision(0, ["", ""], ["b", "c"], ["b", "c"]),
                      decision(1, ["b", "c"], ["a", "a"], ["a"], arrival=False, release=True),
                      decision(2, ["a", "a"], ["b", ""], ["b"], arrival=False, release=True),
                      decision(3, ["b", ""], ["", ""], [], arrival=False, release=True)]
        self.trace[0]["phases"][0]["counts"].update(searches=3, commits=2)
        self.trace[1]["phases"][1]["counts"].update(searches=2, commits=1, resets=2)
        self.trace[2]["phases"][1]["counts"].update(searches=1, commits=1, resets=1)
        entries = [(["a"], [running("b", 1, 500, True), running("c", 1, 80, True)]),
                   (["b"], [running("a", 2, 200, True)]), ([], [running("b", 1, 210, True)]), ([], [])]
        self.rows = [dict(round=t, interval_start_s=t*300, pending=q, running=active)
                     for t, (q, active) in enumerate(entries)]
        result = self.audit()
        self.assertEqual(result["slot_restart_commits"], 2)
        self.assertEqual(result["slot_resumes"], 1)
        self.assertEqual(result["slot_charge_s"], 50)
        self.assertEqual(result["slot_same_round_restarts"], 0)
        b["queue_s"] = 0
        with self.assertRaisesRegex(ValueError, "job ledger"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
