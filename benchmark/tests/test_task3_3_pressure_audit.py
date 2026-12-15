"""Helios pressure audit checks independent timestamps and matched job identities."""
from collections import namedtuple
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_1_analysis import Run, SOURCES
import task3_3_pressure_audit as audit
from task3_3_pressure import compress


def matched():
    manifest = dict(trace_type="helios", policy="share", cpu=6, ram=62.5, percent=50, seed=3301,
                    supply=1.1, rounds=282, skip_rounds=0, overhead="arena", input_map="cards",
                    **dict.fromkeys(SOURCES, "original"))
    record = dict(arrive_round=281, template="cpu_sensitive", batch=256, requested_gpus=2,
                  input_iter=88, model_key="example", family="family", k_samples_per_s=42.,
                  reference_seconds=1., reference_device_key="gpu", reference_source="exact")
    control = Run("helios_c6_s3301_share", manifest, {}, {"job_438": record}, 100)
    pressure = deepcopy(control)
    pressure.manifest.update(rounds=71, arrival_factor=4, pressure_sha256="pressure")
    pressure.jobs["job_438"]["arrive_round"] = 70
    return pressure, control


class TestPressureAudit(unittest.TestCase):
    def test_pressure_cells_are_separate(self):
        cells = audit.cells()
        self.assertEqual(len(cells), 40)
        self.assertEqual({c.trace for c in cells.values()}, {"helios"})
        self.assertNotEqual(audit.BASE, audit.primary.BASE)
        self.assertEqual({c.policy for c in cells.values()}, set(audit.primary.POLICIES))

    def test_right_closed_boundary_deadline_and_source_immutability(self):
        raw = [dict(job_id=str(i), submission_time=str(t), deadline="2000.53")
               for i, t in enumerate((100, 101, 1299, 1300, 1301))]
        before = deepcopy(raw)
        transformed = audit.compressed(raw)
        self.assertEqual(raw, before)
        self.assertEqual([int(r["submission_time"]) for r in transformed], [100, 101, 400, 400, 401])
        for a, b in zip(raw, transformed):
            self.assertEqual(Decimal(a["deadline"]) - int(a["submission_time"]),
                             Decimal(b["deadline"]) - int(b["submission_time"]))
        _, arrivals = audit.primary.window(transformed, 0, 2)
        self.assertEqual([i for i, _ in arrivals.values()], [0, 0, 0, 0, 1])

    def test_same_jobs_and_templates_only_arrivals_change(self):
        pressure, control = matched()
        audit.check_matched(pressure, control)
        self.assertEqual(control.jobs["job_438"]["arrive_round"], 281)
        for key, value in (("arrive_round", 69), ("input_iter", 87), ("template", "low_sensitivity"),
                           ("reference_seconds", 2), ("k_samples_per_s", 40), ("requested_gpus", 4)):
            pressure, control = matched()
            pressure.jobs["job_438"][key] = value
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "different inputs"):
                audit.check_matched(pressure, control)

    def test_unmatched_controls_rejected(self):
        for key, value in (("policy", "joint_retry"), ("arrival_factor", 4),
                           ("seed", 3302), ("rounds", 71), ("trace_sha256", "other")):
            pressure, control = matched()
            control.manifest[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.check_matched(pressure, control)
        pressure, control = matched()
        control.jobs.clear()
        with self.assertRaisesRegex(ValueError, "job set"):
            audit.check_matched(pressure, control)

    def test_changed_pressure_hash_factor_or_bounds(self):
        for key, value in (("pressure_sha256", "other"), ("skip_rounds", 1),
                           ("arrival_factor", 3), ("trace_sha256", "compressed")):
            pressure, _ = matched()
            pressure.manifest.update(trace_filename=audit.primary.TRACES["helios"],
                                     task33_sha256="code", pressure_sha256="code")
            pressure.manifest[key] = value
            with self.subTest(field=key), patch.object(audit, "load_run", return_value=pressure), \
                    patch.object(audit, "code", return_value="code"), \
                    self.assertRaisesRegex(ValueError, "Invalid pressure source"):
                audit.check_config(Path(pressure.name), audit.ARENA, {"trace_hashes": {"helios": "original"}}, {})

    @unittest.skipUnless((audit.ARENA / "traces" / audit.primary.TRACES["helios"]).is_file(),
                         "Requires the official Helios trace")
    def test_launcher_and_independent_raw_csv_reconstruction_agree(self):
        rows = audit.primary.source_rows(audit.ARENA / "traces" / audit.primary.TRACES["helios"])
        start, initial = audit.primary.window(rows, 0, 282)
        origin, expected = audit.primary.window(audit.compressed(rows), 0, 71)
        self.assertEqual((start, len(initial)), (origin, len(expected)))
        self.assertEqual(len(expected), 438)
        event = namedtuple("Event", "job_id sub_time deadline")
        chunks = [[] for _ in range(282)]
        for alias, (i, r) in initial.items():
            self.assertEqual(expected[alias][0], i // 4)
            chunks[i].append(event(alias, int(r["submission_time"]), Decimal(r["deadline"])))
        result = compress(chunks)
        self.assertEqual(len(result), 71)
        observed = [(x.job_id, i, x.sub_time, x.deadline) for i, chunk in enumerate(result) for x in chunk]
        self.assertEqual(observed, [(alias, i, int(r["submission_time"]), Decimal(r["deadline"]))
                                    for alias, (i, r) in expected.items()])


if __name__ == "__main__":
    unittest.main()
