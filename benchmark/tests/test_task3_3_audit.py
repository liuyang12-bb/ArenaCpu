"""Task 3.3 held-out arrivals, profile continuity and rejection of changed inputs."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_9_simulate import make_records
import task3_3_audit as audit


def arrivals(*times):
    return [dict(job_id=f"uuid_{i}", submission_time=str(t), num_iteration="51",
                 model_name="family__1B", batch_size="16", num_gpu="4", gpu_type="gpu")
            for i, t in enumerate(times)]


def fixture():
    raw = arrivals(1000, 1300, 1301, 1601)
    # Construct the replay inputs with the frozen code, without instantiating a simulator.
    chunks = [[NS(job_id=row["job_id"], job_alias=f"job_{i}", iter_num=51,
                  model_name="family__1B", batch_size=16, job_gpu_num=4, job_gpu_type="gpu")]
              for i, row in enumerate(raw[2:], 3)]
    scheduler = NS(_get_best_locality=lambda *args: [2, 2],
                   _get_iter_time=lambda *args, **kw: 1.234)
    records = make_records(chunks, scheduler, 5, {"optimal": []}, 50, 3301, 1.1, False)
    manifest = dict(skip_rounds=1, rounds=2, percent=50, seed=3301, supply=1.1)
    run = NS(manifest=manifest, jobs={v["job"]: v for v in records.values()}, origin=1300)
    nodes = {"a": ("gpu", 2), "b": ("gpu", 2)}
    rates = {"family_1B_16": {"2_gpu_2_n_2_d": [16 / 1.234, False]}}
    return run, raw, nodes, rates


class TestHeldOutInputs(unittest.TestCase):
    def test_inclusive_end_skip_and_source_order(self):
        raw = arrivals(0, 300, 301, 900, 400, 901)
        origin, jobs = audit.window(raw, 1, 2)
        self.assertEqual(origin, 300)
        self.assertEqual({k: t for k, (t, _) in jobs.items()}, {"job_3": 0, "job_4": 1, "job_5": 1})
        self.assertEqual(audit.window(raw, 0, 1)[1].keys(), {"job_1", "job_2"})

    def test_duplicate_or_short_trace_rejected(self):
        raw = arrivals(0, 300, 301)
        with self.assertRaisesRegex(ValueError, "cover"):
            audit.window(raw, 1, 2)
        raw[1]["job_id"] = raw[2]["job_id"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.window(raw, 0, 2)

    def test_multinode_fallback_reference(self):
        run, raw, nodes, rates = fixture()
        audit.check_inputs(run, raw, nodes, rates)
        with self.assertRaisesRegex(ValueError, "Unverified reference layout"):
            audit.check_inputs(run, raw, nodes, {})
        rates["family_1B_16"]["2_gpu_2_n_2_d"][1] = True
        with self.assertRaisesRegex(ValueError, "Trace input mismatch"):
            audit.check_inputs(run, raw, nodes, rates)

    def test_changed_work_seed_supply_or_arrivals(self):
        for field, value in (("input_iter", 11), ("template", "legacy"),
                             ("k_samples_per_s", 5.), ("reference_seconds", 5.),
                             ("arrive_round", 1), ("requested_gpus", 2)):
            run, raw, nodes, rates = fixture()
            run.jobs["job_3"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check_inputs(run, raw, nodes, rates)
        run, raw, nodes, rates = fixture()
        del run.jobs["job_4"]
        with self.assertRaisesRegex(ValueError, "job set"):
            audit.check_inputs(run, raw, nodes, rates)

    def test_changed_trace_hash_or_window_rejected(self):
        meta = {"trace_hashes": {"philly": "correct"}}
        for skip, h in [(2000, "wrong"), (0, "correct")]:
            manifest = dict(trace_type="philly", trace_filename=audit.TRACES["philly"],
                            trace_sha256=h, skip_rounds=skip, rounds=3716)
            with patch.object(audit, "load_run", return_value=NS(manifest=manifest)):
                with self.assertRaisesRegex(ValueError, "Trace or window"):
                    audit.check_config(Path("."), audit.ARENA, meta, {})

    def test_changed_static_table_rejected(self):
        with patch.object(audit, "inputs", return_value={}), patch.object(
                audit, "read_json", return_value={"gpu_rates_sha256": "altered"}):
            with self.assertRaisesRegex(ValueError, "Changed GPU oracle"):
                audit.load_rates(audit.ARENA, audit.ORACLE)

    @unittest.skipUnless((audit.ARENA / audit.OFFICIAL_DB).is_file(), "Requires the official Arena checkout")
    def test_all_source_windows_and_static_supplement(self):
        meta, rates = audit.load_rates(audit.ARENA, audit.ORACLE)
        old = audit.read_json(audit.OLD / "gpu_rates.json")
        self.assertEqual((meta["models"], meta["entries"]), (37, 771))
        self.assertEqual({k: rates[k] for k in old}, old)
        self.assertEqual(rates.keys() - old.keys(), {"wide_resnet_2B_1024", "wide_resnet_4B_1024"})
        nodes = dict(audit.topology(audit.ARENA / audit.SPEC).values())
        for trace, start, count, fallbacks in (("philly", 2545645, 952, 32),
                                              ("helios", 1591029055, 438, 16), ("pai", 1750472, 125, 6)):
            raw = audit.source_rows(audit.ARENA / "traces" / audit.TRACES[trace])
            origin, jobs = audit.window(raw, *audit.WINDOWS[trace])
            native = 0
            for _, row in jobs.values():
                gpu, cards = row["gpu_type"], int(row["num_gpu"])
                width = min(nodes[gpu], cards)
                n = cards // width
                rate, exact = rates[audit.model(row)][f"{n}_{gpu}_{n}_n_{width}_d"]
                self.assertGreater(rate, 0.)
                native += not exact
            self.assertEqual((origin, len(jobs), native), (start, count, fallbacks))


if __name__ == "__main__":
    unittest.main()
