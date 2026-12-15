"""Synthetic checks for Task 4.2 action families, migration debits and archived controls."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
from test_task4_1_audit import decision, move, JOBS, NODES
import task4_1_audit as previous
import task4_2_audit as audit


def swap(**changes):
    proposal = move(kind="swap", source_gpu="v100", budget_mid=4095)
    return dict(proposal, **changes)


def htc(**changes):
    proposal = move(kind="htc", source_gpu="v100", budget_mid=4096)
    return dict(proposal, **changes)


def slots(first="BCDE", second="AFGH", searches=2, **kw):
    row = decision(first=first, second=second, **kw)
    row["phases"][0]["counts"]["searches"] = searches
    return row


def totals(arm, moves, records, **overrides):
    counts = dict(pair_commits=len(moves), pair_trials=len(moves), pair_cards=sum(m["cards"] for m in moves),
                  slot_decisions=len(records))
    for kind in ("grow", "htc", "swap"):
        counts["pair_"+kind] = sum(m["kind"] == kind for m in moves)
    counts.update(overrides)
    audit.policy_checks(arm, counts)
    return audit.exchange_totals(arm, moves, counts, records, NODES, JOBS)


class Audit42(unittest.TestCase):
    def test_unchanged_transfer_and_zero_counts(self):
        legacy = move()
        counts = dict(pair_trials=1, pair_commits=1, pair_cards=1, pair_grow=1)
        old = previous.exchange_totals("transfer", [legacy], counts, [decision()], NODES, JOBS)
        new = audit.exchange_totals("transfer", [legacy], counts, [decision()], NODES, JOBS)
        self.assertEqual({k:new[k] for k in old}, old)
        self.assertEqual(new["pair_swap"], 0)
        for arm in ("share", "compact", "transfer", *audit.m.ARMS):
            audit.policy_checks(arm, dict(slot_decisions=2))
            self.assertEqual(audit.exchange_totals(arm, [], {}, [decision()], NODES, JOBS)["pair_cards"], 0)

    def test_cross_and_swap_are_disjoint(self):
        trace = slots(first="ABCD", second="EFG-")
        self.assertEqual(totals("cross", [htc()], [trace])["pair_htc"], 1)
        with self.assertRaises(ValueError):
            totals("cross", [move(budget_mid=4096)], [slots(first="ABBC")])
        with self.assertRaises(ValueError):
            totals("swap", [htc()], [trace])
        for arm in ("transfer", "cross", "share", "compact"):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                totals(arm, [swap()], [slots()])

    def test_swap_exchanges_device_types_and_requires_two_searches(self):
        result = totals("swap", [swap()], [slots()])
        self.assertEqual((result["pair_swap"], result["pair_commit_searches"], result["pair_cards"]), (1,2,1))
        with self.assertRaisesRegex(ValueError, "search"):
            totals("swap", [swap()], [slots(searches=1)])
        with self.assertRaisesRegex(ValueError, "unreachable"):
            totals("swap", [swap()], [slots(first="ABCD", second="EFGH")])
        with self.assertRaisesRegex(ValueError, "unreachable"):
            totals("swap", [swap()], [slots(second="AAFH")])
        # One subsequent ordinary upgrade can double the donor after the swap.
        grown = totals("swap", [swap()], [slots(second="AAFH", commits=2, searches=3)])
        self.assertEqual(grown["peak_upgrade_steps"], 3)
        with self.assertRaisesRegex(ValueError, "free cards"):
            totals("swap", [swap()], [slots(first="BCD-")])
        with self.assertRaisesRegex(ValueError, "exchange type"):
            totals("swap", [swap(gpu="v100")], [slots()])

    def test_budget_mid_applies_to_each_leg(self):
        result = totals("swap", [swap(budget_mid=3840, budget_after=3584)], [slots(peak=512)])
        self.assertEqual(result["pair_budget_spent"], 512)
        for mid in (4097, 4093, 4095., None, True):
            with self.subTest(mid=mid), self.assertRaises(ValueError):
                totals("swap", [swap(budget_mid=mid)], [slots()])
        for mid in (3839, 3841):
            with self.subTest(mid=mid), self.assertRaises(ValueError):
                totals("swap", [swap(budget_mid=mid, budget_after=3584)], [slots(peak=512)])
        with self.assertRaisesRegex(ValueError, "intermediate"):
            totals("cross", [htc(budget_mid=4095)], [slots(first="ABCD",second="EFG-")])
        with self.assertRaisesRegex(ValueError, "intermediate"):
            totals("balance", [move(saved_s=1)], [slots(first="ABBC")])

    def test_saved_seconds_and_per_arm_totals(self):
        # Cross and Swap can record negative forecasts. Only Balance and Burst reject those moves.
        self.assertEqual(totals("swap", [swap(saved_s=-2)], [slots()])["pair_saved_s"], -2.)
        for arm in ("balance", "burst"):
            actions = [move(budget_mid=4096, saved_s=1.5), htc(round=1, saved_s=2.), swap(round=2, saved_s=3.)]
            rows = [slots(first="ABBC",second="DEFG"), slots(first="ABCD",second="EFG-",t=1), slots(t=2)]
            result = totals(arm, actions, rows)
            self.assertEqual((result["pair_rounds"], result["pair_saved_s"], result["pair_commit_searches"]),
                             (3,6.5,4))
            self.assertEqual(audit.aggregate([result,result])["pair_saved_s"], 13.)
            for bad in (0, 1e-10, -1, None, True, float("nan"), float("inf")):
                with self.subTest(saved_s=bad), self.assertRaisesRegex(ValueError, "savings"):
                    totals(arm, [swap(saved_s=bad)], [slots()])
        with self.assertRaisesRegex(ValueError, "burst"):
            totals("burst", [], [slots()], burst_accepted=1)
        with self.assertRaisesRegex(ValueError, "burst"):
            totals("balance", [], [slots()], burst_proposals=1)
        with self.assertRaisesRegex(ValueError, "burst"):
            totals("burst", [], [slots()], burst_smaller=2, burst_proposals=1)
        with self.assertRaisesRegex(ValueError, "counters"):
            totals("burst", [], [slots()], pair_time_rejected=1)

    def test_steps_participants_and_counters(self):
        trace = slots(commits=2, searches=4)
        second = swap(step=4, donor="F", receiver="C", budget_before=4094, budget_mid=4094)
        self.assertEqual(totals("swap", [swap(),second], [trace])["peak_upgrade_steps"], 4)
        for change in (dict(receiver="B"), dict(donor="F",receiver="F"), dict(step=3), dict(step=5),
                       dict(budget_before=4096), dict(cards=16), dict(idle=1), dict(gain=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                totals("swap", [swap(),dict(second,**change)], [trace])
        with self.assertRaisesRegex(ValueError, "budget"):
            totals("swap", [swap()], [slots(commits=10, searches=11)])
        with self.assertRaisesRegex(ValueError, "counters"):
            totals("swap", [swap()], [slots()], pair_swap=0)
        with self.assertRaisesRegex(ValueError, "outside"):
            totals("swap", [swap(round=2)], [slots()])

    def test_archive_signature_covers_reused_arms(self):
        base, old = Path("current"), Path("previous/runs")
        signatures = {name: {"jobs.json":name} for name in ("share","compact","transfer")}
        for name, files in signatures.items():
            audit.check_archive(old/name, base, name, files, signatures)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Reused"):
                audit.check_archive(old/name, base, name, {"jobs.json":"drift"}, signatures)
        with self.assertRaisesRegex(ValueError, "Reused"):
            audit.check_archive(old/"swap", base, "swap", {}, signatures)
        audit.check_archive(base/"runs/transfer", base, "transfer", {}, {})


if __name__ == "__main__":
    unittest.main()
