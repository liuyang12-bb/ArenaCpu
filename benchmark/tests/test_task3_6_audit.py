"""Check the independent Task 3.6 inputs and a minimal drained replay for each policy."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_6_audit as audit
from task2_8_prepare import read_json, write_json
from task3_1_analysis import load_run


NODES = {"node_01": ("a100", 1)}
RATES = {"bert_1B_1": {"1_a100_1_n_1_d": [2., True]}}


def example(base, policy):
    cell = audit.matrix.Cell("high", 6, 3601, policy)
    path = audit.matrix.folder(base, cell)
    m = dict(cell._asdict(), shadow=False, trace_type="philly", skip_rounds=0, rounds=1, input_map="cards",
             trace_sha256="trace", topology_sha256="cluster",
             task34_sha256=audit.code("task3_4_run"), intervention_sha256=audit.code("task3_4_policy"),
             ram=62.5, swap_exceptions=0, invalid_candidates=0, freeze_sha256="test",
             final_state_sha256=audit.code("task3_3_small_checked"))
    job = dict(job="job_1", arrive_round=0, batch=1, input_iter=5, template="low_sensitivity",
               requested_gpus=1, k_samples_per_s=100., reference_seconds=2.5, model_key="bert_1B_1",
               start_time_s=0, completion_time_s=300, jct_s=300, queue_s=0, remaining_iterations=0., changes=1)
    metrics = dict(gpu_runtime_modules=[], submitted=1, completed=1, rounds=2,
                   stop_reason="drained", gpu_rounds_by_lookup={"exact": 1}, schedule_total_wall_s=.02)
    state = dict(job="job_1", nodes=[["node_01", 1, 6, 62.5]], gpu="a100",
                 gpu_samples_per_s=2., effective_samples_per_s=2., evidence="exact",
                 remaining_iterations=5., changed=True)
    data = {} if policy == "share" else dict(retry={}, intervention={})
    for key, value in (("run", m), ("jobs", [job]), ("metrics", metrics), ("schedule", dict(durations_s=[.01, .01])),
                       ("policy", data), ("swap_events", []), ("rejections", [])):
        write_json(path / (key + ".json"), value)
    (path / "stderr.log").touch()
    logs = ["decisions"]
    if policy != "share":
        logs.append("events")
        (path / "admissions.jsonl").touch()
    if policy == "preview":
        write_json(path / "telemetry.json", {"counts": {}})
        logs.extend(["trials", "timing"])
    for key in logs:
        with gzip.open(path / (key + ".jsonl.gz"), "wb"):
            pass
    with gzip.open(path / "rounds.jsonl.gz", "wt", encoding="utf-8") as stream:
        for i in range(2):
            print(json.dumps(dict(round=i, interval_start_s=i * 300, running=[state] if i == 0 else [],
                                  pending=[])), file=stream)
    return path


class Audit36(unittest.TestCase):
    def test_derivation_uses_executed_work_and_ceiling_clock(self):
        raw = [dict(job_id=str(i), model_name="bert__1B", batch_size="1", num_gpu="1", gpu_type="a100",
                    num_iteration="7680039", submission_time="1234", deadline="1324.25") for i in range(3)]
        # Each job contributes 192,000 * 500 GPU ms. The 320-card cluster
        # at reference load 3 therefore needs exactly one submission round.
        rows, length = audit.derive(raw, [10, 11, 17], 3, NODES, RATES)
        self.assertEqual(length, 1)
        self.assertEqual([r["submission_time"] for r in rows], ["10", "53", "310"])
        self.assertEqual(rows[1]["deadline"], "143.25")
        self.assertEqual(rows[0]["num_iteration"], "960004")
        self.assertEqual(raw[1]["submission_time"], "1234")
        raw[0]["num_iteration"] = "7680040"
        self.assertEqual(audit.derive(raw, [10, 11, 17], 3, NODES, RATES)[1], 2)

    def test_topology_preserves_order_and_node_counts(self):
        with TemporaryDirectory() as tmp:
            original, reduced = Path(tmp) / "full.json", Path(tmp) / "reduced.json"
            counts = dict(a100=80, v100=20, a40=160, a10=160)
            write_json(original, [{k: dict(node_num=v) for k, v in counts.items()}])
            small = {k: dict(node_num=v // 4) for k, v in counts.items()}
            write_json(reduced, [small])
            self.assertEqual(sum(n for _, n in audit.check_topology(original, reduced).values()), 320)
            for bad in (dict(reversed(list(small.items()))), dict(small, a40=dict(node_num=39))):
                write_json(reduced, [bad])
                with self.assertRaises(ValueError):
                    audit.check_topology(original, reduced)

    def test_matrix_rejects_missing_group_and_duplicate_cells(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "runs").mkdir()
            with self.assertRaisesRegex(ValueError, "Missing replays"):
                audit.planned(base, False)
            with patch.object(audit.matrix, "CELLS", audit.matrix.CELLS + audit.matrix.CELLS[:1]), \
                    self.assertRaisesRegex(ValueError, "Incomplete protocol"):
                audit.planned(base, False)

    def test_manifest_pins_provenance_policy_and_window(self):
        with TemporaryDirectory() as tmp, patch.object(audit, "code", return_value="hash"):
            cell = audit.matrix.Cell("high", 6, 3601, "preview")
            run = load_run(example(Path(tmp), cell.policy))
            frozen = {k: run.manifest.get(k, "frozen") for k in audit.primary.CONTROLS}
            frozen.update({key + "_sha256": "hash" for key in audit.primary.CODES})
            versions = {key + "_sha256": "hash" for key in {**audit.PINS, **audit.NEW_PINS}}
            run.manifest.update(frozen, **versions, window="custom", trace_filename=audit.matrix.TRACE,
                                task33_sha256="hash", task36_sha256="hash", matrix36_sha256="hash",
                                original_topology_sha256=frozen["topology_sha256"], move_ram=True, wall_seconds=1.)
            expected = dict(freeze_sha256="test", rounds=1)
            with patch.object(audit, "read_json", side_effect=lambda path: frozen if path == audit.primary.FROZEN
                              else dict(versions=versions)):
                audit.check_manifest(run, cell, expected)
                for key in ("rounds", "window", "policy", "move_ram", "original_topology_sha256", "policy35_sha256",
                            "matrix36_sha256", "freeze_sha256", "allocator_sha256", "final_state_sha256"):
                    with self.subTest(key=key), patch.dict(run.manifest, {key: None}), self.assertRaises(ValueError):
                        audit.check_manifest(run, cell, expected)

    def test_execution_decision_audit_and_cache(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for policy in audit.POLICIES:
                with self.subTest(policy=policy):
                    path = example(base, policy)
                    run = load_run(path)
                    args = ((path, run, NODES), base / "cache", RATES, "oracle", {"task3_6_audit": "test"}, False)
                    row = audit.validate(*args)
                    self.assertEqual(row["full_rounds"], {"early": 1, "drain": 0})
                    self.assertEqual(row["policy"], policy)
                    self.assertEqual(row["decisions"]["policy"], policy)
                    self.assertNotIn("task36", audit.trials.WINDOWS)
                    self.assertEqual(audit.validate(*args), row)
                    write_json(path / "schedule.json", dict(durations_s=[.02]))
                    with self.assertRaisesRegex(ValueError, "duration"):
                        audit.validate(*args)

    def test_work_and_gpu_limits_are_enforced(self):
        bad = dict(round=0, running=[{"nodes": [["n", 321, 1, 1]]}])
        with self.assertRaisesRegex(ValueError, "GPU budget"):
            list(audit.capacity_rows([bad], 1, 320, Counter()))
        with TemporaryDirectory() as tmp:
            path = example(Path(tmp), "recover")
            job, = read_json(path / "jobs.json")
            write_json(path / "jobs.json", [dict(job, input_iter=6)])
            with self.assertRaisesRegex(ValueError, "Nonconserved work"):
                audit.verify_execution(path, load_run(path), NODES, RATES)

    def test_preview_trial_must_have_matching_decision(self):
        with TemporaryDirectory() as tmp:
            path = example(Path(tmp), "preview")
            with gzip.open(path / "trials.jsonl.gz", "wt", encoding="utf8") as stream:
                print(json.dumps({"kind": "arrival", "cpu": []}), file=stream)
            with self.assertRaisesRegex(ValueError, "paired trial"):
                audit.check_decisions(path, load_run(path), NODES, RATES, audit.payload(path, "preview"))
            self.assertNotIn("task36", audit.trials.WINDOWS)

    def test_logged_arrival_switch_requires_a_better_score(self):
        with TemporaryDirectory() as tmp:
            path = example(Path(tmp), "joint_retry")
            event = dict(kind="arrival", round=0, job="job_1", selected=1, arena=0, scores=[1., 1.])
            with gzip.open(path / "decisions.jsonl.gz", "wt", encoding="utf8") as stream:
                print(json.dumps(event), file=stream)
            with self.assertRaisesRegex(ValueError, "Invalid arrival reranking"):
                audit.check_decisions(path, load_run(path), NODES, RATES, audit.payload(path, "joint_retry"))


if __name__ == "__main__":
    unittest.main()
