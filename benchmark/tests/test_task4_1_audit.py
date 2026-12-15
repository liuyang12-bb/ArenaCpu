"""Exercise physical and accounting invariants without reading experimental results."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_1_audit as audit


NODES = {"node1": ("a100", 4), "node2": ("v100", 4)}
JOBS = set("ABCDEFGH")


def move(**kw):
    row = dict(round=0, kind="grow", donor="A", receiver="B", gpu="a100", source_gpu="a100",
               cards=1, idle=0, gain=.2, budget_before=4096, budget_after=4094, local_budget=256, step=2)
    return dict(row, **kw)


def decision(commits=1, first="ABBC", second="DEEF", t=0, peak=2):
    counts = dict(commits=commits, peak_pass_debit=peak)
    return dict(round=t, phases=[dict(name=audit.UPGRADE, counts=counts)], limits=audit.LIMITS,
                after={"node1": ["" if c=="-" else c for c in first],
                       "node2": ["" if c=="-" else c for c in second]})


def totals(moves, decisions, arm="transfer", **kw):
    stats = dict(pair_commits=len(moves), pair_trials=len(moves), pair_cards=sum(m["cards"] for m in moves),
                 pair_grow=sum(m["kind"]=="grow" for m in moves), pair_htc=sum(m["kind"]=="htc" for m in moves))
    stats.update(kw)
    audit.policy_checks(arm, dict(stats, slot_decisions=len(decisions)))
    return audit.exchange_totals(arm, moves, stats, decisions, NODES, JOBS)


class Audit41(unittest.TestCase):
    def test_empty_counters_and_single_grow(self):
        for arm in ("share", "compact", "density", "reclaim", "transfer"):
            audit.policy_checks(arm, dict(slot_decisions=5))
        empty = audit.exchange_totals("density", [], {}, [decision(4)], NODES, JOBS)
        self.assertEqual(empty["peak_upgrade_steps"], 4)
        grow = totals([move()], [decision()], arm="reclaim")
        self.assertEqual(grow["pair_budget_spent"], 2)
        self.assertEqual(grow["pair_gain_sum"], .2)
        self.assertEqual(grow["peak_upgrade_steps"], 2)
        self.assertEqual(audit.aggregate([grow, empty])["peak_upgrade_steps"], 4)

    def test_kind_and_source_type(self):
        htc = move(kind="htc", source_gpu="v100")
        trace = decision(first="ABCD", second="EFG-")
        self.assertEqual(totals([htc], [trace])["pair_htc"], 1)
        for arm in ("reclaim", "density"):
            with self.assertRaises(ValueError):
                totals([htc], [trace], arm=arm)
        for invalid in (move(kind="htc"), move(source_gpu="v100"), move(gpu="made-up"), move(kind="other")):
            with self.assertRaises(ValueError):
                totals([invalid], [decision()])
        with self.assertRaisesRegex(ValueError, "source cards"):
            totals([htc], [decision(first="ABCD", second="EFGH")])

    def test_move_aliases_idle_and_projected_gain(self):
        for change in (dict(receiver="A"), dict(donor="Z"), dict(donor="H"), dict(gain=0),
                       dict(gain=float("nan")), dict(gain=float("inf")), dict(gain=True), dict(cards=0),
                       dict(idle=-1), dict(idle=1), dict(round=2), dict(round=False), dict(step=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                totals([move(**change)], [decision()])
        with self.assertRaisesRegex(ValueError, "free cards"):
            totals([move()], [decision(first="ABB-")])

    def test_move_count_and_ten_step_limit(self):
        self.assertEqual(totals([move(step=10)], [decision(9)])["peak_upgrade_steps"], 10)
        with self.assertRaisesRegex(ValueError, "budget"):
            totals([move(step=10)], [decision(10)])
        with self.assertRaisesRegex(ValueError, "budget"):
            totals([move()], [decision(0)])
        for change in (dict(pair_commits=0), dict(pair_trials=0), dict(pair_trials=3),
                       dict(pair_grow=0), dict(pair_cards=2), dict(pair_preview_rejected=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                totals([move()], [decision()], **change)

    def test_multiple_moves_no_reuse_until_new_round(self):
        b = move(step=4, donor="D", receiver="E", gpu="v100", source_gpu="v100",
                 budget_before=4094, budget_after=4094)
        self.assertEqual(totals([move(), b], [decision(2)])["pair_rounds"], 1)
        for change in (dict(step=3), dict(step=5), dict(receiver="A"), dict(donor="B"),
                       dict(budget_before=4096), dict(budget_before=4093, budget_after=4093)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                totals([move(), dict(b, **change)], [decision(2, peak=4)])
        repeat = totals([move(), move(round=1)], [decision(), decision(t=1)])
        self.assertEqual((repeat["pair_rounds"], repeat["pair_commits"]), (2, 2))
        with self.assertRaisesRegex(ValueError, "Unordered"):
            totals([move(round=1), move()], [decision(), decision(t=1)])

    def test_migration_balance_and_local_limits(self):
        for change in (dict(budget_before=4097), dict(budget_after=4097), dict(budget_before=4095),
                       dict(local_budget=257), dict(local_budget=0), dict(budget_after=-1),
                       dict(budget_after=4093), dict(budget_before=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                totals([move(**change)], [decision()])
        with self.assertRaises(ValueError):
            totals([move(budget_after=4096-257)], [decision(peak=257)])

    def test_ordinary_growth_or_type_change_after_exchange(self):
        # An ordinary upgrade can still double the donor after the two-step exchange.
        self.assertEqual(totals([move()], [decision(2, first="AABB")])["peak_upgrade_steps"], 3)
        with self.assertRaisesRegex(ValueError, "unreachable"):
            totals([move()], [decision(1, first="AABB")])
        self.assertEqual(totals([move()], [decision(2, first="-BBC", second="AEEF")])["pair_cards"], 1)
        with self.assertRaisesRegex(ValueError, "unreachable"):
            totals([move()], [decision(2, first="-BBC", second="AAEF")])

    def test_previews_and_admission_counts(self):
        stats = dict(slot_decisions=5, arrival_batches=4, reordered_batches=2, first_proposals=1,
                     first_accepted=1, fit_multiple=1, preview_candidates=2)
        for arm in ("compact", *audit.m.ARMS):
            audit.policy_checks(arm, stats)
            for change in (dict(first_accepted=2), dict(alternate_attempts=1), dict(fit_service_calls=-1),
                           dict(preview_candidates=1), dict(reordered_batches=5)):
                with self.subTest(arm=arm, change=change), self.assertRaises(ValueError):
                    audit.policy_checks(arm, dict(stats, **change))


if __name__ == "__main__":
    unittest.main()
