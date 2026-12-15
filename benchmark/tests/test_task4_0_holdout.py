"""Check Task 4.0 input provenance, isolated Share dispatch and physical slot verification."""
from contextlib import contextmanager, redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
from test_task3_8_holdout import trace
import task4_0_holdout as h


class Holdout40(unittest.TestCase):
    def test_exact_range_after_prior_holds(self):
        raw = trace()
        old = h.prior.OFFSET, h.prior.END, h.prior.SEEDS
        with patch.object(h.audit37.primary, "source_rows", lambda p: raw if p.name == h.CLOCK else []):
            blocks = list(h.windows(Path(".")))
        self.assertEqual(old, (h.prior.OFFSET, h.prior.END, h.prior.SEEDS))
        self.assertEqual([s for s, _ in blocks], list(range(4001, 4009)))
        self.assertTrue(all(len(b) == 160 for _, b in blocks))
        self.assertEqual([r for _, b in blocks for r in b], raw[5888:7168])
        self.assertEqual(set(h.CELLS), {(m, 3, 6, False, s, "share")
                                       for m in (30, 90) for s in range(4001, 4009)})
        self.assertEqual(len({h.inputs(h.BASE, c) for c in h.CELLS}), 16)
        self.assertEqual(len({h.folder(h.BASE, c) for c in h.CELLS}), 16)
        self.assertEqual(h.folder(h.BASE, h.CELLS[0]), h.BASE/"runs/m90_l3_c6_free_s4001_share")

    def test_reject_duplicate_overlap_and_invalid_clock(self):
        for change in (dict(job_id="5887"), dict(job_id="3500"), dict(job_id="2550"), dict(job_id="7167"),
                       dict(job_id="other"), dict(duration="0"), dict(submission_time="1"), dict(num_gpu="8")):
            raw = trace()
            raw[5888].update(change)
            with self.subTest(change=change), patch.object(h.audit37.primary, "source_rows",
                    lambda p: raw if p.name == h.CLOCK else [dict(job_id="other")]):
                with self.assertRaises(ValueError):
                    list(h.windows(Path(".")))

    def test_generation_keeps_prior_versions_and_scopes_window_override(self):
        raw = trace()
        archive = h.read_json(h.prior.BASE/"freeze.json")
        previous = h.generator.windows, h.generator.SEEDS, h.generator.CELLS, h.generator.END

        def sample(*args):
            selected = list(h.generator.windows(Path(".")))
            self.assertEqual(selected[0], (4001, raw[5888:6048]))
            self.assertEqual(selected[-1], (4008, raw[7008:7168]))
            self.assertEqual((h.generator.SEEDS, h.generator.CELLS, h.generator.END), (h.SEEDS, h.CELLS, 7168))
            return dict(archive, holdout_sha256=archive["holdout38_sha256"])

        with patch.object(h.audit37.primary, "source_rows", lambda p: raw if p.name == h.CLOCK else []), \
                patch.object(h.generator, "build", sample):
            frozen = h.build(h.BASE, h.ARENA)
        self.assertEqual(previous, (h.generator.windows, h.generator.SEEDS, h.generator.CELLS, h.generator.END))
        self.assertEqual(frozen["holdout39_freeze_sha256"], h.digest(h.prior.BASE/"freeze.json"))
        self.assertEqual(frozen["holdout_sha256"], h.code("task4_0_holdout"))
        self.assertEqual(frozen["trace39_sha256"], h.code("task3_9_trace"))
        self.assertEqual(frozen["slots39_sha256"], h.code("task3_9_slots"))

    def test_capture_wraps_only_selected_share_and_rejects_recorder_drift(self):
        events = []

        @contextmanager
        def capture(p):
            events.append(("open", p))
            yield
            events.append(("close", p))

        modules = dict(task3_7_run=SimpleNamespace(replay=lambda *args: events.append(("run", args))),
                       task3_9_trace=SimpleNamespace(capture=capture))
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            base = Path(tmp)
            h.write_json(base/"freeze.json", dict(holdout_sha256=h.digest(Path(h.__file__)), trace39_sha256="ok"))
            sha = h.digest(base/"freeze.json")
            with patch.object(h, "code", return_value="changed"), self.assertRaisesRegex(ValueError, "drift"):
                h.replay_one(base, h.ARENA, 0, sha)
            self.assertEqual(events, [])
            with patch.object(h, "code", return_value="ok"):
                h.replay_one(base, h.ARENA, 0, sha)
            p = h.folder(base, h.CELLS[0])
            self.assertEqual(events, [("open", p), ("run", (base, h.ARENA, h.CELLS[0], sha)), ("close", p)])

    def test_worker_dispatch_and_partial_resume(self):
        with TemporaryDirectory() as tmp, patch.object(h, "verify"), patch.object(h.subprocess, "run") as run, \
                redirect_stdout(io.StringIO()):
            base = Path(tmp)
            h.write_json(base/"freeze.json", {})
            h.launch(base, h.ARENA, 4, False)
            indices = set()
            for call in run.call_args_list:
                cmd = call.args[0]
                indices.add(int(cmd[cmd.index("--index")+1]))
                self.assertIn("one", cmd)
                self.assertEqual(call.kwargs["stdout"], h.subprocess.DEVNULL)
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    self.assertEqual(call.kwargs["env"][k], "1")
            self.assertEqual(run.call_count, 16)
            self.assertEqual(indices, set(range(16)))
            h.folder(base, h.CELLS[0]).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Partial"):
                h.launch(base, h.ARENA, 4, True)

    def test_slot_agreement_required_before_publication(self):
        stats = dict(slot_startups=160, slot_job_rounds=200, slot_gpu_rounds=222, slot_decisions=3,
                     slot_quiet_rounds=2)
        rows = [dict(run=h.folder(h.BASE, c).name, artifact_sha256={h.SLOTS: "hash"}, jobs=160,
                     observed_job_rounds=200, observed_gpu_rounds=222, rounds=5) for c in h.CELLS]
        result = dict(runs=rows, auditor_sha256="ledger")
        with patch.object(h, "verify_slots", return_value=stats), patch.object(h, "topology"), \
                patch.object(h, "digest", return_value="hash"):
            h.confirm_slots(h.BASE, result)
            self.assertEqual(result["verified_slot_controls"], 16)
            self.assertTrue(all(r["slots"] == stats for r in rows))
            for field in ("jobs", "observed_job_rounds", "observed_gpu_rounds", "rounds"):
                with patch.dict(rows[0], {field: 1}), self.assertRaisesRegex(ValueError, "slot ledger"):
                    h.confirm_slots(h.BASE, result)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                h.confirm_slots(h.BASE, dict(runs=rows[:-1] + [rows[0]]))


if __name__ == "__main__":
    unittest.main()
