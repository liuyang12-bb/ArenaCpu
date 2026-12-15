import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_0_slots import changes, endpoint


def row(**placements):
    return {"round": 1, "running": [
        {"job": j, "nodes": [[node, count, 6 * count, 62.5 * count] for node, count in loc.items()]}
        for j, loc in placements.items()]}


def upgrade(base, replacement=None):
    return {"kind": "upgrade", "base": base, "selected": None if replacement is None else 0,
            "candidates": [{"rows": replacement}] if replacement is not None else []}


class SlotRecoveryTests(unittest.TestCase):
    def test_last_upgrade_only_and_equal_card_slot_change(self):
        state = row(a={"node_01": 2}, b={"node_01": 2})
        base = {"node_01": ["a", "a", "b", "b"]}
        previous = endpoint([upgrade(base)], state, {})
        current = endpoint([upgrade({}), upgrade(base, {"node_01": ["b", "a", "a", "b"]})], state, previous)
        self.assertEqual(current["a"], frozenset({("node_01", 1), ("node_01", 2)}))
        self.assertEqual(changes(current, previous), {"a": True, "b": True})

    def test_cleanup_swaps_whole_rows_preserving_slot_indices(self):
        state = row(a={"node_02": 4}, b={"node_01": 1}, c={"node_01": 3})
        base = {"node_01": ["a"] * 4, "node_02": ["c", "c", "b", "c"]}
        current = endpoint([upgrade(base)], state, {})
        self.assertEqual(current["b"], frozenset({("node_01", 2)}))
        self.assertEqual(len(current["a"]), 4)
        self.assertTrue(all(changes(current, {}).values()))
        self.assertEqual(endpoint([], state, current), current)

    def test_ambiguous_sources_leave_job_missing(self):
        state = row(a={"node_01": 2, "node_02": 2})
        base = {"node_01": ["a", "a", "", ""], "node_02": ["", "", "a", "a"]}
        current = endpoint([upgrade(base)], state, {})
        self.assertIsNone(current["a"])
        self.assertIsNone(changes(current, {})["a"])
        self.assertIsNone(changes({"a": frozenset({("node_01", 0)})}, current)["a"])

    def test_shrinking_without_new_slots_does_not_incur_a_charge(self):
        before = {"a": frozenset(("node_01", k) for k in range(4))}
        after = endpoint([upgrade({"node_01": ["", "a", "a", ""]})], row(a={"node_01": 2}), before)
        self.assertFalse(changes(after, before)["a"])


if __name__ == "__main__":
    unittest.main()
