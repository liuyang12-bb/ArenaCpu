"""Check Task 4.2 input provenance, isolated Share dispatch and physical slot verification."""
from contextlib import contextmanager, redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_2_holdout as h
from test_task4_1_holdout import population


class Holdout42(unittest.TestCase):
    def test_next_three_windows_in_file_order(self):
        raw, official, dummy, templates, ticks = population()
        late = raw[-1825:]
        late[1280]["duration"] = "90000000"
        selected, early, meta = h.select(raw, official, dummy, templates, ticks)
        self.assertEqual(early, raw[:7168])
        self.assertEqual(selected, late[1280:1760])
        self.assertEqual(meta["previous_late_excluded"], 1280)
        self.assertEqual(meta["previous_late_overlap"], 0)
        self.assertEqual(meta["eligible_jobs"], 1825)
        self.assertEqual(meta["unused_after_selection"], 65)
        self.assertEqual(meta["selected_unused_dummy_overlap"], 480)
        self.assertEqual(meta["previous_late_sha256"], h.matrix36.fingerprint(h.matrix36.as_csv(late[:1280])))
        self.assertEqual(meta["selected_sha256"], h.matrix36.fingerprint(h.matrix36.as_csv(selected)))
        tables = {h.CLOCK: raw, h.SOURCE: [dict(job_id=k, num_gpu="1") for k in dummy]}
        with patch.object(h.audit37.primary, "source_rows",
                          lambda p: tables.get(p.name, [dict(job_id="official")])), \
                patch.object(h.matrix36, "pool", return_value=(templates, ticks)), \
                patch.object(h, "archive_checks", return_value={}), patch.object(h, "late_archive") as check, \
                patch.object(h, "digest", return_value="hash"):
            blocks = list(h.windows(Path(".")))
            self.assertEqual(blocks, [(4401+i, selected[i*160:(i+1)*160]) for i in range(3)])
            self.assertEqual(check.call_count, 2)
        self.assertEqual(set(h.CELLS), {(m, 3, 6, False, s, "share")
                                       for m in (30, 90) for s in range(4401, 4404)})
        self.assertEqual(len({h.inputs(h.BASE, c) for c in h.CELLS}), 6)
        self.assertEqual(h.folder(h.BASE,h.CELLS[0]), h.BASE/"runs/m90_l3_c6_free_s4401_share")

    def test_reject_reused_ids_and_bad_new_clocks(self):
        for change in (dict(job_id="old7167"), dict(job_id="dummy2047"), dict(job_id="new1279"),
                       dict(job_id="new1759"), dict(job_id="official"), dict(duration="0"),
                       dict(num_gpu="8"), dict(submission_time="1")):
            args = population()
            args[0][-1825+1280].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                h.select(*args)
        args = population()
        first = args[0][-1825+1280]["submission_time"]
        for row in args[0][-1825+1280:-1825+1440]:
            row["submission_time"] = first
        with self.assertRaisesRegex(ValueError, "clock"):
            h.select(*args)

    def test_check_preceding_execution_and_reject_reordered_archive(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            previous = [dict(job_id=str(i)) for i in range(1280)]
            key = h.matrix36.fingerprint(h.matrix36.as_csv(previous))
            inputs, runs = {}, []
            for i in range(4):
                name = f"s{i}"
                path = base/"inputs"/name/h.TRACE
                path.parent.mkdir(parents=True)
                path.write_bytes(h.matrix36.as_csv(previous[320*i:320*(i+1)]))
                sha = h.digest(path)
                inputs[name] = dict(trace_sha256=sha, source_begin=i*320,
                                    source_end_exclusive=(i+1)*320, jobs=320)
                runs.append(dict(trace_sha256=sha))
            h.write_json(base/"freeze.json", dict(cells=4, inputs=inputs, source_end_exclusive=1280))
            h.write_json(base/"audit.json", dict(complete_matrix=True, freeze_sha256=h.digest(base/"freeze.json"),
                                                 runs=runs))
            self.assertEqual(h.late_archive(base, {"new"}, key)["distinct_executed"], 1280)
            with self.assertRaisesRegex(ValueError, "identities"):
                h.late_archive(base, {"1279"}, key)
            with self.assertRaisesRegex(ValueError, "identities"):
                h.late_archive(base, {"new"}, "different")
            path.write_bytes(h.matrix36.as_csv(previous[-320:][::-1]))
            with self.assertRaisesRegex(ValueError, "input"):
                h.late_archive(base, {"new"}, key)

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
            with self.assertRaisesRegex(ValueError, "three workers"):
                h.launch(base, h.ARENA, 4, False)
            h.launch(base, h.ARENA, 3, False)
            indices = set()
            for call in run.call_args_list:
                cmd = call.args[0]
                indices.add(int(cmd[cmd.index("--index")+1]))
                self.assertIn("one", cmd)
                self.assertEqual(call.kwargs["stdout"], h.subprocess.DEVNULL)
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    self.assertEqual(call.kwargs["env"][k], "1")
            self.assertEqual(run.call_count, 6)
            self.assertEqual(indices, set(range(6)))
            h.folder(base, h.CELLS[0]).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Partial"):
                h.launch(base, h.ARENA, 3, True)

    def test_slot_agreement_required_before_publication(self):
        stats = dict(slot_startups=160, slot_job_rounds=200, slot_gpu_rounds=222, slot_decisions=3,
                     slot_quiet_rounds=2)
        rows = [dict(run=h.folder(h.BASE, c).name, artifact_sha256={h.SLOTS: "hash"}, jobs=160,
                     observed_job_rounds=200, observed_gpu_rounds=222, rounds=5) for c in h.CELLS]
        result = dict(runs=rows, auditor_sha256="ledger")
        with patch.object(h, "verify_slots", return_value=stats), patch.object(h, "topology"), \
                patch.object(h, "digest", return_value="hash"):
            h.confirm_slots(h.BASE, result)
            self.assertEqual(result["verified_slot_controls"], 6)
            self.assertTrue(all(r["slots"] == stats for r in rows))
            for field in ("jobs", "observed_job_rounds", "observed_gpu_rounds", "rounds"):
                with patch.dict(rows[0], {field: 1}), self.assertRaisesRegex(ValueError, "slot ledger"):
                    h.confirm_slots(h.BASE, result)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                h.confirm_slots(h.BASE, dict(runs=rows[:-1] + [rows[0]]))


if __name__ == "__main__":
    unittest.main()
