from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_5_audit as audit


def event(t, ready, levels, attempts, stop="empty"):
    return dict(round=t, ready=ready, levels=levels, attempts=attempts, stop=stop)


def phase(name, **counts):
    return dict(name=name, counts=counts)


def decision(t, phases, before=()):
    return dict(round=t, limits=dict(audit.LIMITS), before={"n":list(before)}, phases=phases)


class Task45QueueAudit(TestCase):
    def test_short_and_backfill_differ_until_first_failure(self):
        levels = dict(a=1,b=1,c=1,d=1,e=2)
        seconds = dict(a=8,b=7,c=2,d=2,e=1)
        expected = {"fifo":"abcd", "short":"cdba", "backfill":"acdb"}
        for mode, order in expected.items():
            attempts, stop, backfills = audit.reconstruct(list(levels), levels, seconds, mode,
                                                        {"c","d"}, {"c"}, 0)
            self.assertEqual([j for j,_ in attempts], list(order))
            self.assertEqual(stop, "blocked")
            self.assertEqual(backfills, 0 if mode=="short" else 2)
            with self.assertRaisesRegex(ValueError, "Unauthorized"):
                audit.reconstruct(list(levels), levels, seconds, mode, {"c","d","e"}, {"c"}, 0)

    def test_backfill_starts_only_after_a_failure(self):
        seq = list("abcd")
        levels = dict.fromkeys(seq, 2)
        seconds = dict(a=30,b=20,c=10,d=2)
        attempts, stop, n = audit.reconstruct(seq, levels, seconds, "backfill", set("ad"), set(), 0)
        self.assertEqual(attempts, [["a", True], ["b", False], ["d", True], ["c", False]])
        self.assertEqual((stop, n), ("empty", 1))

    def test_priority_precedes_age_and_stop_precedes_capacity(self):
        levels = dict(a=3,b=1,c=2)
        scores = dict(a=1,b=5,c=2)
        attempts, stop, _ = audit.reconstruct(list(levels), levels, scores, "short", {"b"}, set(), 127)
        self.assertEqual((attempts,stop), ([["b",True]],"capacity"))
        self.assertEqual(audit.reconstruct(["a"], levels, scores, "fifo", {"a"}, set(), 127)[1], "empty")
        self.assertEqual(audit.reconstruct(["a"], levels, scores, "fifo", set(), set(), 128)[1], "capacity")
        self.assertEqual(audit.reconstruct([], levels, scores, "fifo", set(), set(), 128)[1], "empty")

    def test_limit_applies_to_old_successes_only(self):
        ready = [str(i) for i in range(105)]
        old = set(ready[:102])
        levels = dict.fromkeys(ready, 1)
        attempts, stop, _ = audit.reconstruct(ready,levels,{},"fifo",set(ready[2:102]),old,0)
        self.assertEqual((len(attempts), stop), (102, "limit"))
        self.assertEqual(audit.reconstruct(ready,levels,{},"fifo",set(ready),set(),0)[1], "empty")

    def test_promotion_over_two_quiet_periods_and_joint_fit(self):
        logs = [event(24,["a","b"],[1,1],[["a",True],["b",False]])]
        labels = {"a":3,"b":1}
        jobs = {"a":{"arrive_round":0},"b":{"arrive_round":24}}
        row = decision(24, [phase(audit.INTRO), phase(audit.RESTART), phase(audit.SWAP,commits=1),
                            phase(audit.FIT,resets=1,searches=2,commits=1),
                            phase(audit.UPGRADE,resets=1), phase(audit.SWAP,commits=1)], ["done"])
        def invoke(events, decision):
            a = audit.LaunchAudit(jobs, labels, 12, "fifo", dict(a=10,b=1), events)
            counts = Counter()
            a(decision,{"b"},{"done"},{"a"},{"a"},{"b"},set(),counts,"")
            return counts
        stats = invoke(logs, row)
        self.assertEqual((stats["mq_promotions"],stats["mq_promoted_starts"],stats["mq_level_1_starts"]),
                         (2,1,1))
        self.assertEqual((stats["slot_fit_commits"],stats["mq_pending_starts"],stats["mq_new_starts"]),
                         (1,1,0))
        for key, changed in (("levels",[2,1]), ("ready",["b","a"]), ("stop","blocked"),
                             ("attempts",[["a",1],["b",False]]), ("attempts",[["a",True]]),
                             ("attempts",[["b",False],["a",True]])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                invoke([logs[0] | {key:changed}], row)
        for pos, altered in ((1,dict(resets=1)), (3,dict(resets=2)), (3,dict(commits=0)),
                             (3,dict(peak_iterations=257,iterations=257)), (4,dict(resets=0))):
            bad = deepcopy(row)
            bad["phases"][pos]["counts"].update(altered)
            with self.subTest(pos=pos, altered=altered), self.assertRaises(ValueError):
                invoke(logs,bad)

    def test_release_without_arrivals_and_terminal_empty_event(self):
        jobs = {"j":dict(arrive_round=0, start_time_s=600, completion_time_s=900,
                         remaining_iterations=0,queue_s=300)}
        logs = [event(1,["j"],[2],[["j",True]]), event(2,[],[],[])]
        a = audit.LaunchAudit(jobs, {"j":2},12,"short",{"j":1},logs)
        first = decision(1,[phase(audit.INTRO),phase(audit.RESTART,resets=1,commits=1,searches=1),
                            phase(audit.UPGRADE,resets=1),phase(audit.SWAP,commits=1)], ["done"])
        final = decision(2,[phase(audit.INTRO),phase(audit.RESTART),phase(audit.UPGRADE),
                            phase(audit.SWAP,commits=1)], ["j"])
        stats = Counter(slot_startups=1)
        a(first,set(),{"done"},{"j"},{"j"},set(),set(),stats,"")
        with self.assertRaises(ValueError):
            a.finish(stats,300)
        a(final,set(),{"j"},set(),set(),set(),set(),stats,"")
        a.finish(stats,300)
        self.assertEqual(stats["slot_restart_commits"],1)
        jobs["j"]["queue_s"] = 600
        with self.assertRaises(ValueError):
            a.finish(stats,300)

    def test_running_jobs_do_not_return_to_queue(self):
        a = audit.LaunchAudit({"j":{"arrive_round":0}}, {"j":1}, 12, "fifo", {"j":3}, [{}])
        a.started.add("j")
        with self.assertRaisesRegex(ValueError, "suspended"):
            a(decision(5,[],["j"]), set(),{"done"},set(),set(),{"j"},set(),Counter(),"")

    def test_same_window_and_labels_paired(self):
        r = dict(seed=4601, scenario="balanced", paired_sha256="input", levels_sha256="levels")
        audit.paired([r,r | {"scenario":"slow"},r | {"scenario":"ordinary","levels_sha256":"other"}])
        with self.assertRaises(ValueError):
            audit.paired([r,r | {"scenario":"fast","levels_sha256":"other"}])
        with self.assertRaises(ValueError):
            audit.paired([r,r | {"scenario":"ordinary","paired_sha256":"other"}])

    def test_full_matrix_required(self):
        plan = dict(periods=audit.SCENARIOS, scenarios=list(audit.SCENARIOS), seeds=list(range(4601,4609)),
                    policies=audit.m.POLICIES)
        self.assertEqual(len(audit.planned(plan)), 240)
        with self.assertRaises(ValueError):
            audit.planned(plan | {"policies":plan["policies"][:-1]})
