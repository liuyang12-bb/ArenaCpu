"""Seven-policy host, queue, and final-state validation contracts."""
from contextlib import ExitStack
import csv
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import read_json, write_json
from task3_1_analysis import Run, INPUTS, SOURCES
import task3_4_audit as audit


def fixture(policy):
    m = dict.fromkeys(SOURCES, "frozen")
    m.update(policy=policy, cpu=6, ram=62.5, skip_rounds=0, rounds=1440, seed=2901, percent=50,
             supply=1.1, overhead="arena", input_map="cards", trace_type="philly", wall_seconds=1.,
             task33_sha256="frozen", trace_filename=audit.primary.TRACES["philly"], swap_exceptions=0,
             final_state_sha256=audit.code("task3_3_small_checked"), invalid_candidates=0)
    job = dict.fromkeys(INPUTS, "fixed")
    job.update(job="job_1", arrive_round=0, batch=1, input_iter=5, template="low_sensitivity",
               requested_gpus=1, k_samples_per_s=100., reference_seconds=2.5, model_key="model",
               start_time_s=0, completion_time_s=300, jct_s=300, queue_s=0,
               remaining_iterations=0., changes=1)
    metrics = dict(gpu_runtime_modules=[], submitted=1, completed=1, rounds=2,
                   stop_reason="drained", gpu_rounds_by_lookup={"exact": 1})
    return Run(f"philly_c6_s2901_{policy}", m, metrics, {"job_1": job}, 0)


class TestAudit(unittest.TestCase):
    def test_joint_contract_does_not_rename_results(self):
        for name in audit.POLICIES:
            original = fixture(name)
            expected = "joint_retry" if name in audit.NEW else name
            view = audit.execution_view(original)
            self.assertEqual(view.manifest["policy"], expected)
            self.assertEqual(original.manifest["policy"], name)
            self.assertEqual(view.name, original.name)
        with self.assertRaisesRegex(ValueError, "Unknown policy"):
            audit.execution_view(fixture("unknown"))

    def test_paired_inputs_and_coverage(self):
        runs = [fixture(p) for p in audit.POLICIES]
        self.assertFalse(audit.check_groups(runs, True)[0]["missing"])
        self.assertEqual(audit.check_groups(runs[:-1])[0]["missing"], ["combined"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit.check_groups(runs[:-1], True)
        with self.assertRaisesRegex(ValueError, "repeated"):
            audit.check_groups(runs + runs[:1])
        runs[-1].jobs["job_1"]["input_iter"] += 1
        with self.assertRaisesRegex(ValueError, "different inputs"):
            audit.check_groups(runs)

    def test_mandatory_guard_and_retry_pins(self):
        meta = {"trace_hashes": {"philly": "frozen"}}
        run = fixture("admit")
        m = run.manifest
        run.jobs = dict.fromkeys(range(794))
        for k in audit.primary.CONTROLS:
            m.setdefault(k, "frozen")
        m["final_state_sha256"] = "frozen"
        m.update({k + "_sha256": "frozen" for k in audit.primary.CODES})
        with patch.object(audit, "code", return_value="frozen"), \
                patch.object(audit, "read_json", return_value=m.copy()):
            self.assertTrue(audit.check_manifest(run, meta))
            for k in ("retry_sha256", "final_state_sha256", "trace_sha256", "allocator_sha256"):
                with self.subTest(field=k), patch.dict(m, {k: "bad"}), self.assertRaises(ValueError):
                    audit.check_manifest(run, meta)

    def test_rejections_must_have_invalid_last_state(self):
        run = fixture("recover")
        run.manifest["invalid_candidates"] = 1
        rates = {"model": {"1_gpu_1_n_1_d": [2., True]}}
        first = ["shrinked", "job_1", "gpu", 2, 1, [2], [1]]
        last = ["shrinked", "job_1", "gpu", 4, 2, [4], [2]]
        with TemporaryDirectory() as root:
            path = Path(root)
            write_json(path / "rejections.json", [{"changes": [first, last]}])
            self.assertEqual(audit.audit_rejections(path, run, rates)["invalid_candidates"], 1)
            write_json(path / "rejections.json", [{"changes": [last, first]}])
            with self.assertRaisesRegex(ValueError, "no infeasible"):
                audit.audit_rejections(path, run, rates)

    def test_streaming_ledger_veto_and_export(self):
        run = fixture("combined")
        item = dict(job="job_1", nodes=[["node", 1, 6, 62.5]], gpu="gpu",
                    gpu_samples_per_s=2., effective_samples_per_s=2., evidence="exact",
                    remaining_iterations=5., changed=True)
        rates = {"model": {"1_gpu_1_n_1_d": [2., True]}}
        with TemporaryDirectory() as root, ExitStack() as stack:
            runs, out = Path(root) / "runs", Path(root) / "out"
            path = runs / run.name
            path.mkdir(parents=True)
            for key, data in (("run", run.manifest), ("metrics", run.metrics), ("jobs", list(run.jobs.values())),
                              ("swap_events", []), ("rejections", []), ("policy", {"retry": {"attempts": 1,
                                                                                              "rejected": 1}})):
                write_json(path / (key + ".json"), data)
            for filename in ("admissions.jsonl", "stderr.log"):
                (path / filename).touch()
            with gzip.open(path / "decisions.jsonl.gz", "wb"):
                pass
            with gzip.open(path / "rounds.jsonl.gz", "wt", encoding="utf8") as f:
                for i in range(2):
                    print(json.dumps(dict(round=i, interval_start_s=300 * i, pending=[],
                                          running=[item] if i == 0 else [])), file=f)
            # Mock only large inputs and their manifest checks. Exercise the real
            # host, queue, retry, final-state, fingerprint and serialization paths.
            stack.enter_context(patch.object(audit, "check_manifest", return_value=True))
            stack.enter_context(patch.object(audit, "topology", return_value={"node": ("gpu", 1)}))
            stack.enter_context(patch.object(audit.primary, "source_rows", return_value=[]))
            stack.enter_context(patch.object(audit.primary, "check_inputs"))
            stack.enter_context(patch.object(audit.primary, "load_rates",
                                             return_value=({"gpu_rates_sha256": "oracle"}, rates)))
            result = audit.audit(runs, out)
            self.assertEqual(result["active_job_rounds"], 1)
            self.assertFalse(result["complete_groups"])
            self.assertEqual(read_json(out / "audit.json")["runs"][0]["policy"], "combined")
            with (out / "audit.csv").open(encoding="utf8", newline="") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual((row["policy"], row["accepted_arrivals"]), ("combined", "0"))
            write_json(path / "policy.json", {"retry": {"attempts": 1}})
            with self.assertRaisesRegex(ValueError, "Missing retry outcomes"):
                audit.validate(path)


if __name__ == "__main__":
    unittest.main()
