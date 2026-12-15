"""Regression tests for independent job reconstruction and realized GPU limits."""
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from test_task3_6_audit import example, NODES, RATES
from task2_8_prepare import read_json, write_json
from task3_1_analysis import load_run
import task3_7_audit as audit


def block():
    return [dict(job_id=str(i), submission_time=str(i+7000), deadline=str(i+7123), duration="600")
            for i in range(audit.JOBS)]


def oracle():
    widths = {"a100": 4, "v100": 16, "a10": 2, "a40": 2}
    rates = {}
    for model, batch, gpu in audit.MODELS:
        mk = model.replace("__", "_") + "_" + str(batch)
        for cards in (1, 2, 4):
            w = min(widths[gpu], cards)
            n = cards // w
            rates.setdefault(mk, {})[f"{n}_{gpu}_{n}_n_{w}_d"] = (batch * 2, True)
    return {f"node_{i}": pair for i, pair in enumerate(widths.items())}, rates


class Audit37(unittest.TestCase):
    def test_balanced_templates_and_nested_requested_counts(self):
        source = block()
        previous = None
        for mix in audit.MIXES:
            data, labels, length = audit.derive(source, 3701, mix, 3, *oracle())
            self.assertEqual(Counter(labels.values()), {"low_sensitivity": 80, "cpu_sensitive": 40,
                                                      "cpu_cache_sensitive": 40})
            self.assertEqual(Counter(r["model_name"] for r in data),
                             {"moe__690M": 80, "bert__760M": 40, "wide_resnet__500M": 40})
            self.assertEqual(sum(r["num_gpu"] == "1" for r in data), mix * 160 // 100)
            self.assertEqual(sum(r["num_gpu"] == "4" for r in data), audit.FOUR[mix])
            if previous:
                for a, b in zip(previous[0], data, strict=True):
                    self.assertGreaterEqual(int(a["num_gpu"]), int(b["num_gpu"]))
                    for key in ("job_id", "model_name", "gpu_type", "batch_size", "num_iteration"):
                        self.assertEqual(a[key], b[key])
                self.assertEqual(previous[1], labels)
            previous = data, labels

    def test_integer_load_boundary_and_deadlines(self):
        source = block()
        # 144 singletons + 8 two-card and 8 four-card jobs, each at 600 reference seconds.
        data, labels, length = audit.derive(source, 3708, 90, 3, *oracle())
        self.assertEqual(length, 1)
        self.assertEqual(data[0]["num_iteration"], "6000")
        self.assertEqual(data[1]["submission_time"], "7002")
        self.assertEqual(data[1]["deadline"], "7125")
        self.assertEqual(data[-1]["submission_time"], "7300")
        source[-1]["duration"] = "601"
        self.assertEqual(audit.derive(source, 3708, 90, 3, *oracle())[2], 2)
        self.assertEqual(audit.derive(source, 3708, 90, 6, *oracle())[2], 1)

    def test_missing_reference_is_rejected(self):
        nodes, rates = oracle()
        rates["moe_690M_256"]["1_a10_1_n_1_d"] = (512, False)
        with self.assertRaisesRegex(ValueError, "cannot use a fallback"):
            audit.derive(block(), 3703, 90, 3, nodes, rates)
        del rates["moe_690M_256"]["1_a10_1_n_1_d"]
        with self.assertRaisesRegex(ValueError, "Missing request"):
            audit.derive(block(), 3703, 90, 3, nodes, rates)

    def test_cap_accounts_for_all_nodes_and_drain(self):
        jobs = dict(x=dict(requested_gpus=2), y=dict(requested_gpus=1))
        rows = [dict(round=0, running=[dict(job="x", nodes=[["A", 1], ["B", 1]])]),
                dict(round=1, running=[dict(job="x", nodes=[["A", 2], ["B", 2]]),
                                       dict(job="y", nodes=[["C", 1]])]),
                dict(round=2, running=[dict(job="x", nodes=[["A", 4]])])]
        check = audit.exposure(rows, jobs, False)
        self.assertEqual(tuple(check[k] for k in audit.WIDTHS), (1, 2, 4, 4))
        self.assertEqual(check["observed_gpu_rounds"], 11)
        self.assertEqual(audit.exposure(rows[:1], jobs, True)["expanded_jobs"], 0)
        with self.assertRaisesRegex(ValueError, "Above request at round 1"):
            audit.exposure(rows, jobs, True)

    def test_same_size_wrong_topology_rejected(self):
        with TemporaryDirectory() as tmp:
            src, target = Path(tmp)/"original.json", Path(tmp)/"derived.json"
            counts = dict(a100=80, v100=20, a40=160, a10=160)
            write_json(src, [{k: dict(node_num=n) for k, n in counts.items()}])
            small = {k: dict(node_num=n // 10) for k, n in counts.items()}
            write_json(target, [small])
            self.assertEqual(sum(n for _, n in audit.check_topology(src, target).values()), 128)
            broken = dict(small, a40=dict(node_num=17), a10=dict(node_num=15))
            for wrong in (broken, dict(reversed(list(small.items())))):
                write_json(target, [wrong])
                with self.assertRaises(ValueError):
                    audit.check_topology(src, target)

    def test_incomplete_matrix_and_duplicate_pair_rejected(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "runs").mkdir()
            with self.assertRaisesRegex(ValueError, "Missing replays"):
                audit.planned(base, False)
            with patch.object(audit.matrix, "CELLS", audit.matrix.CELLS + audit.matrix.CELLS[:1]), \
                    self.assertRaisesRegex(ValueError, "duplicate"):
                audit.planned(base, False)

    def test_custom_template_identity_and_oracle(self):
        with TemporaryDirectory() as tmp:
            run = load_run(example(Path(tmp), "share"))
            run.manifest.update(percent=50, supply=1.1)
            job = run.jobs["job_1"]
            job.update(k_samples_per_s=2.2, family="bert", reference_device_key="1_a100_1_n_1_d",
                       reference_source="requested_official_exact")
            raw = [dict(job_id="x", submission_time="0", batch_size="1", num_iteration="25",
                        gpu_type="a100", model_name="bert__1B", num_gpu="1")]
            original = audit.primary.assign_classes
            audit.check_jobs(run, raw, NODES, {"x": job["template"]}, RATES)
            with self.assertRaisesRegex(ValueError, "Template assignment"):
                audit.check_jobs(run, raw, NODES, {"x": "cpu_sensitive"}, RATES)
            self.assertIs(audit.primary.assign_classes, original)

    def test_control_pins_labels_and_ceiling(self):
        with TemporaryDirectory() as tmp, patch.object(audit, "code", return_value="hash"):
            cell = audit.matrix.Cell(90, 3, 6, True, 3701, "preview")
            run = load_run(example(Path(tmp), cell.policy))
            frozen = {k: run.manifest.get(k, "frozen") for k in audit.primary.CONTROLS}
            frozen.update({key + "_sha256": "hash" for key in audit.primary.CODES})
            versions = {key + "_sha256": "hash" for key in {**audit.PINS, **audit.NEW_PINS}}
            run.manifest.update(frozen, **versions, **cell._asdict(), scenario=cell.scenario, window="custom",
                                trace_filename=audit.matrix.TRACE, task33_sha256="hash", labels_sha256="abc",
                                task37_sha256="hash", matrix37_sha256="hash", final_state_sha256="hash",
                                original_topology_sha256=frozen["topology_sha256"], move_ram=True, wall_seconds=1.)
            expected = dict(rounds=1, labels_sha256="abc")
            with patch.object(audit, "read_json", side_effect=lambda path: frozen if path == audit.primary.FROZEN
                              else dict(versions=versions)):
                audit.check_manifest(run, cell, expected)
                for field, x in (("mix", 30), ("capped", False), ("capped", 1), ("load", 6),
                                 ("labels_sha256", "other"), ("policy35_sha256", "changed")):
                    with self.subTest(field=field, value=x), patch.dict(run.manifest, {field: x}), \
                            self.assertRaises(ValueError):
                        audit.check_manifest(run, cell, expected)

    def test_replayed_decisions_and_artifact_cache(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for policy in ("share", "preview"):
                path = example(base, policy)
                m = read_json(path/"run.json")
                write_json(path/"run.json", dict(m, mix=90, load=3, capped=True))
                run = load_run(path)
                args = ((path, run, NODES, True), base / "cache", RATES, "oracle", {"task3_7_audit": "test"}, False)
                row = audit.validate(*args)
                self.assertEqual(row["policy"], policy)
                self.assertEqual(row["decisions"]["policy"], policy)
                self.assertEqual(row["expanded_job_rounds"], 0)
                self.assertEqual(row, audit.validate(*args))
                write_json(path/"schedule.json", dict(durations_s=[.1, .1]))
                with self.assertRaisesRegex(ValueError, "duration"):
                    audit.validate(*args)


if __name__ == "__main__":
    unittest.main()
