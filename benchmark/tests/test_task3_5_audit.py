"""Task 3.5 execution, control provenance, and matrix coverage."""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import write_json
from task3_1_analysis import INPUTS, SOURCES, Run
import task3_5_audit as audit


def fixture(policy):
    m = dict.fromkeys(SOURCES, "frozen")
    m.update(policy=policy, cpu=6, ram=62.5, skip_rounds=0, rounds=1440, seed=2901, percent=50,
             supply=1.1, overhead="arena", input_map="cards", trace_type="philly", wall_seconds=1.,
             task33_sha256="frozen", trace_filename=audit.primary.TRACES["philly"], swap_exceptions=0,
             final_state_sha256=audit.code("task3_3_small_checked"), invalid_candidates=0, shadow=False,
             move_ram=policy != "fixed_ram")
    job = dict.fromkeys(INPUTS, "fixed")
    job.update(job="job_1", arrive_round=0, batch=1, input_iter=5, template="low_sensitivity",
               requested_gpus=1, k_samples_per_s=100., reference_seconds=2.5, model_key="model",
               start_time_s=0, completion_time_s=300, jct_s=300, queue_s=0, remaining_iterations=0., changes=1)
    metrics = dict(gpu_runtime_modules=[], submitted=1, completed=1, rounds=2,
                   stop_reason="drained", gpu_rounds_by_lookup={"exact": 1})
    return Run(audit.dirname(6, 2901, policy), m, metrics, {"job_1": job}, 0)


def example(root, policy):
    run = fixture(policy)
    path = root / "runs" / run.name
    path.mkdir(parents=True)
    for key, data in (("run", run.manifest), ("metrics", run.metrics), ("jobs", list(run.jobs.values())),
                      ("swap_events", []), ("rejections", []), ("policy", {"retry": {}}), ("telemetry", {})):
        write_json(path / (key + ".json"), data)
    for file in ("admissions.jsonl", "stderr.log"):
        (path / file).touch()
    for file in ("events", "trials", "decisions", "timing"):
        with gzip.open(path / (file + ".jsonl.gz"), "wb"):
            pass
    item = dict(job="job_1", nodes=[["node", 1, 6, 62.5]], gpu="gpu",
                gpu_samples_per_s=2., effective_samples_per_s=2., evidence="exact",
                remaining_iterations=5., changed=True)
    with gzip.open(path / "rounds.jsonl.gz", "wt", encoding="utf8") as f:
        for i in range(2):
            print(json.dumps(dict(round=i, interval_start_s=300 * i, pending=[],
                                  running=[item] if i == 0 else [])), file=f)
    return path


class Task35Execution(unittest.TestCase):
    def test_matrix_blocks_missing_full_cells_and_extra_policies(self):
        self.assertEqual(len(list(audit.selection("main").cells())), 80)
        with self.assertRaises(ValueError):
            audit.selection("dev", [3])
        with self.assertRaises(ValueError):
            audit.selection("main", seed=[3301, 3301])
        subset = audit.selection("dev", policy=["preview"])
        self.assertFalse(subset.full)
        cells = [fixture(p) for p in subset.policies]
        self.assertEqual(set(audit.check_groups(cells, subset)[0]["missing"]), set(audit.NEW[1:]))
        with self.assertRaisesRegex(ValueError, "Missing cells"):
            audit.check_groups(cells, audit.selection("dev"))
        with self.assertRaisesRegex(ValueError, "Unexpected replay"):
            audit.check_groups(cells + cells[:1], subset)
        cells[-1].jobs["job_1"]["template"] = "changed"
        with self.assertRaisesRegex(ValueError, "different inputs"):
            audit.check_groups(cells, subset)
        with self.assertRaisesRegex(ValueError, "Missing cells"):
            audit.check_groups([], audit.selection("main"))

    def test_ram_and_versions_verified_before_execution(self):
        run = fixture("fixed_ram")
        m = run.manifest
        for k in {**audit.PINS, **audit.NEW_PINS}:
            m[k + "_sha256"] = "pinned"
        with patch.object(audit, "code", return_value="pinned"), \
                patch.object(audit.prior, "check_manifest", return_value=True) as base:
            self.assertTrue(audit.check_manifest(run, {}))
            self.assertEqual(base.call_args.args[0].manifest["policy"], "recover")
            self.assertEqual(run.manifest["policy"], "fixed_ram")
            for key in ("move_ram", "shadow", "task35_sha256", "policy35_sha256", "preview35_sha256"):
                with self.subTest(key=key), patch.dict(m, {key: True}), self.assertRaises(ValueError):
                    audit.check_manifest(run, {})

    def test_prior_ledger_hashes_include_additional_decision_log_and_guard(self):
        run = fixture("recover")
        meta = {"gpu_rates_sha256": "oracle"}
        row = dict(run=run.name, policy="recover", cpu=6, seed=2901, jobs=1, rounds=2,
                   invalid_candidates=0, swap_exceptions=0, budget_violations=0, rate_mismatches=0,
                   auditor_sha256=audit.code("task3_4_audit"), primary_auditor_sha256=audit.code("task3_3_audit"),
                   guard_auditor_sha256=audit.code("task3_3_small_audit"), gpu_rates_sha256="oracle",
                   artifact_sha256={"jobs.json": "x"}, rejection_log_sha256="y")
        decisions = {"events.jsonl.gz": "z", "jobs.json": "x"}
        files = dict(decisions, **{"rejections.json": "y"})
        self.assertEqual(audit.reuse(run, row, decisions, files, meta)["source"], "task3_4")
        for file in files:
            with self.subTest(file=file), patch.dict(files, {file: "changed"}), self.assertRaises(ValueError):
                audit.reuse(run, row, decisions, files, meta)
        with patch.dict(decisions, {"jobs.json": "other"}), self.assertRaisesRegex(ValueError, "Contradictory"):
            audit.reuse(run, row, decisions, files, meta)

    def test_streamed_execution_cache_invalidates_on_content_change(self):
        rates = {"model": {"1_gpu_1_n_1_d": [2., True]}}
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            path = example(root, "fixed_ram")
            stack.enter_context(patch.object(audit, "check_manifest", return_value=True))
            stack.enter_context(patch.object(audit, "topology", return_value={"node": ("gpu", 1)}))
            stack.enter_context(patch.object(audit.primary, "source_rows", return_value=[]))
            stack.enter_context(patch.object(audit.primary, "check_inputs"))
            stack.enter_context(patch.object(audit.primary, "load_rates",
                                             return_value=({"gpu_rates_sha256": "oracle"}, rates)))
            args = (path, root / "cache", audit.ARENA, audit.primary.ORACLE)
            with patch.object(audit, "verify_execution", wraps=audit.verify_execution) as verify:
                first = audit.validate(*args)
                self.assertEqual(first["scopes"]["all"]["ram_changed_job_rounds"], 0)
                self.assertEqual(first["policy"], "fixed_ram")
                self.assertEqual(first, audit.validate(*args))
                self.assertEqual(verify.call_count, 1)
                write_json(path / "telemetry.json", {"changed": 1})
                self.assertNotEqual(first["artifact_sha256"], audit.validate(*args)["artifact_sha256"])
                self.assertEqual(verify.call_count, 2)
                write_json(path / "policy.json", {"retry": {"attempts": 1}})
                with self.assertRaisesRegex(ValueError, "Missing retry outcomes"):
                    audit.validate(*args)

    def test_fixed_ram_host_forbids_cache_transfers(self):
        run = fixture("fixed_ram")
        host = audit.HostAudit(audit.view(run, "cpu_only"), {"node": ("gpu", 2)}, audit.read_json(audit.CATALOG),
                               {"model": {"1_gpu_1_n_1_d": [2., True]}})
        with self.assertRaisesRegex(ValueError, "Forbidden RAM reassignment"):
            host._check("job_1", "gpu", (("node", 1, 6, 31.25, 2),))


if __name__ == "__main__":
    unittest.main()
