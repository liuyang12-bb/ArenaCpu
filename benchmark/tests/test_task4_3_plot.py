"""Check the Task 4.3 figure selection, signed scales and digest handling."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
from task2_8_prepare import digest, write_json
from task3_3_load import write_csv
from task3_1_plot import plt
import task4_3_plot as p


def fixture(base):
    policies = ["share", "priority", "dynamic", "release", "joint", "noise"]
    plan = dict(stage="short", policies=policies, seeds=[4701, 4702, 4703], jobs=160, primary="joint")
    write_json(base/"freeze.json", plan)
    write_json(base/"audit.json", {})
    contrasts = [(arm, "share") for arm in policies[1:]] + [(arm, "priority") for arm in policies[2:]]
    contrasts.append(("noise", "joint"))
    summary = [dict(policy=arm, control=ref, gain_pct=2, lo95=-4, hi95=15, mean_jct_s=980,
                    control_mean_jct_s=1000, p95_jct_s=2300, mean_queue_s=240, jobs=480, windows=3,
                    p95_jct_saved_s=-300, mean_queue_saved_s=0, over25_hits=1) for arm, ref in contrasts]
    rows = [dict(policy=arm, control=ref, seed=seed, gain_pct=value) for arm, ref in contrasts
            for seed, value in zip(plan["seeds"], [-16., -12., 34.])]
    write_csv(base/"summary.csv", summary)
    write_csv(base/"pairs.csv", rows)
    write_json(base/"analysis.json", dict(stage="short", seeds=plan["seeds"], comparisons=contrasts,
               freeze_sha256=digest(base/"freeze.json"), audit_sha256=digest(base/"audit.json"),
               output_sha256={n: digest(base/n) for n in ("summary.csv", "pairs.csv")}))


class Plot43(unittest.TestCase):
    def test_all_arms_negative_windows_and_correct_controls(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            fixture(base)
            plan, data = p.checked(base)
            self.assertEqual([r[0] for r in data], plan["policies"][1:])
            self.assertIsNone(data[0][2])
            self.assertEqual(data[-1][2]["control"], "priority")
            low, high, _ = p.bounds(data)
            self.assertLess(low, -16.)
            self.assertGreater(high, 34.)
            with patch.object(p, "style"):
                fig = p.figure(plan, data)
                self.addCleanup(plt.close, fig)
                self.assertEqual(len(fig.axes[0].collections), 10)
                self.assertIn("-5.00", [t.get_text() for t in fig.axes[1].texts])
            (base/"pairs.csv").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "Changed pairs"):
                p.checked(base)

    def test_axis_includes_both_interval_ends(self):
        data = [("priority", {"lo95": -45, "hi95": 70, "gain_pct": 7}, None, [2, 6])]
        low, high, ticks = p.bounds(data)
        self.assertLess(low, -45)
        self.assertGreater(high, 70)
        self.assertIn(0, ticks)
