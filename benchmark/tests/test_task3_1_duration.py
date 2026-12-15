import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_1_duration import collect, durations, changed_steps, placement, summarize, write_json


def encode(row):
    return (json.dumps(row, separators=(",", ":")) + "\n").encode()


def choice(i, nodes, selected=1):
    return encode(dict(round=i, kind="upgrade", selected=selected, arena=0, nodes=nodes,
                       candidates=[["other", 2, 1], ["target", 1, 2]]))


def snapshot(i, nodes=None, pending=False):
    running = [dict(job="target", nodes=nodes, changed=True)] if nodes else []
    return encode(dict(round=i, running=running, pending=["target"] if pending else []))


class DurationTests(unittest.TestCase):
    def test_multiple_steps_one_round_and_return_after_resize(self):
        steps = [choice(0, [["n", 1]]), choice(0, [["m", 1], ["n", 1]]),
                 choice(1, [], None), choice(2, [["m", 1]], 0)]
        starts, counts = changed_steps(steps, 5)
        self.assertEqual(counts["upgrade_stopped"], 1)
        self.assertEqual(counts["upgrade_changed_target"], 2)
        rows = [snapshot(0, [["n", 1, 4, 5], ["m", 1, 3, 4]]),
                snapshot(1, [["m", 1, 2, 1], ["n", 1, 4, 3]]),
                snapshot(2, [["n", 2], ["m", 2]]), snapshot(3, [["n", 1], ["m", 1]]), snapshot(4)]
        self.assertEqual(list(durations(rows, starts, 5)),
                         [(0, 0, "overwritten"), (0, 2, "relocated_or_resized")])

    def test_pending_and_completion_are_distinct(self):
        starts, _ = changed_steps([choice(i, [["n", 1]]) for i in (0, 2)], 4)
        rows = [snapshot(0, [["n", 1]]), snapshot(1, pending=True), snapshot(2, [["n", 1]]), snapshot(3)]
        self.assertEqual(list(durations(rows, starts, 4)), [(0, 1, "pending"), (2, 1, "finished")])
        self.assertIsNone(summarize([])["median_rounds"])

    def test_rejects_incomplete_runs_and_bad_steps(self):
        with self.assertRaises(ValueError):
            list(durations([snapshot(0)], {}, 2))
        with self.assertRaises(ValueError):
            list(durations([snapshot(1)], {}, 1))
        with self.assertRaises(ValueError):
            list(durations([snapshot(0, [["node", 1]])], {}, 1))
        with self.assertRaises(ValueError):
            changed_steps([choice(1, [["node", 1]])], 1)
        with self.assertRaises(ValueError):
            placement([["n", 1], ["n", 2]])

    def test_scope_by_start_no_censoring_and_log_validation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_json(folder / "run.json", dict(policy="host_aware", cpu=3, seed=2901, rounds=1440,
                                                  wall_seconds=1, swap_exceptions=0))
            write_json(folder / "metrics.json", dict(rounds=1460, stop_reason="drained",
                                                      completed=1, submitted=1))
            stats = dict(upgrade_with_options=3, upgrade_applied=3, upgrade_changed_target=3)
            write_json(folder / "policy.json", stats)
            with gzip.open(folder / "decisions.jsonl.gz", "wb") as file:
                for i in (959, 1439, 1440):
                    file.write(choice(i, [["n", 1]]))
            with gzip.open(folder / "rounds.jsonl.gz", "wb") as file:
                for i in range(1460):
                    file.write(snapshot(i, [["n", 1]] if 959 <= i < 964 or 1439 <= i < 1459 else None))
            report = collect(folder)[0]["scopes"]
            self.assertEqual(report["submission"]["changed_steps"], 2)
            self.assertEqual(report["busy_960_1439"]["at_least_20"], 1)
            self.assertEqual(report["drain"]["median_rounds"], 19)
            self.assertEqual(report["all"]["at_least_5"], 3)
            self.assertEqual(report["all"]["median_rounds"], 19)
            write_json(folder / "policy.json", dict(stats, upgrade_changed_target=2))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                collect(folder)


if __name__ == "__main__":
    unittest.main()
