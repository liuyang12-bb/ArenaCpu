"""Check Task 4.1 input provenance, isolated Share dispatch and physical slot verification."""
from contextlib import contextmanager, redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_1_holdout as h


def row(uid, time, cards=1):
    return dict(job_id=uid, submission_time=str(time), num_gpu=str(cards), duration="1", deadline="500")


def population():
    early = [row("old"+str(i), i) for i in range(7231)]
    templates = [row("dummy"+str(i), i) for i in range(2048)]
    official = {"official"}
    start = h.matrix36.CUTOFF
    late = [row("new"+str(i), start+i, (1, 2, 4)[i%3]) for i in range(1825)]
    late[18]["duration"] = "100000000"
    skipped = [row("official", start), row("old7167", start), row("dummy2047", start), row("eight", start, 8)]
    return early+skipped+late, official, h.ids(templates+late), templates, early[:2048]


class Holdout41(unittest.TestCase):
    def test_new_filter_includes_cutoff_and_unexecuted_dummy_ids(self):
        raw, official, dummy, templates, ticks = population()
        rows, prior, meta = h.select(raw, official, dummy, templates, ticks)
        self.assertEqual(prior, raw[:7168])
        self.assertEqual(rows, raw[-1825:][:1280])
        self.assertEqual(rows[0]["submission_time"], str(h.matrix36.CUTOFF))
        self.assertEqual(rows[18]["duration"], "100000000")
        self.assertEqual((meta["eligible_jobs"], meta["selected_jobs"]), (1825, 1280))
        self.assertEqual(meta["excluded_overlap"], 0)
        self.assertEqual(meta["eligible_unused_dummy_overlap"], 1825)
        self.assertEqual(meta["selected_unused_dummy_overlap"], 1280)
        self.assertEqual(meta["selected_sha256"], h.matrix36.fingerprint(h.matrix36.as_csv(rows)))

    def test_reject_bad_timeline_repetition_or_hidden_source_reuse(self):
        for change in (dict(job_id="old7167"), dict(job_id="dummy2047"), dict(job_id="new27"),
                       dict(job_id="official"), dict(duration="0"), dict(num_gpu="8"), dict(submission_time="1")):
            args = population()
            args[0][-1825+7].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                h.select(*args)
        args = population()
        args[0][-1825+1]["submission_time"] = str(h.matrix36.CUTOFF+4)
        with self.assertRaisesRegex(ValueError, "order"):
            h.select(*args)
        args = population()
        with self.assertRaisesRegex(ValueError, "exclusion history"):
            h.select(*args[:-1], args[-1][::-1])

    def test_windows_are_sequential_and_paired(self):
        raw, official, dummy, templates, ticks = population()
        mock_rows = {h.CLOCK: raw, h.SOURCE: [row(uid, 0) for uid in dummy]}
        with patch.object(h.audit37.primary, "source_rows",
                          lambda p: mock_rows.get(p.name, [row("official", 0)])), \
                patch.object(h.matrix36, "pool", return_value=(templates, ticks)), \
                patch.object(h, "archive_checks", return_value={}), patch.object(h, "digest", return_value="ok"):
            blocks = list(h.windows(Path(".")))
        self.assertEqual([s for s, _ in blocks], list(range(4201, 4209)))
        self.assertTrue(all(len(b) == 160 for _, b in blocks))
        self.assertEqual([r for _, b in blocks for r in b], raw[-1825:][:1280])
        self.assertEqual(set(h.CELLS), {(m, 3, 6, False, s, "share")
                                       for m in (30, 90) for s in range(4201, 4209)})
        self.assertEqual(len({h.inputs(h.BASE, c) for c in h.CELLS}), 16)
        self.assertEqual(len({h.folder(h.BASE, c) for c in h.CELLS}), 16)
        self.assertEqual(h.folder(h.BASE, h.CELLS[0]), h.BASE/"runs/m90_l3_c6_free_s4201_share")

    def test_confirm_archived_raw_and_clock_ids_and_reject_payload_drift(self):
        with TemporaryDirectory() as tmp, patch.object(h, "ROOT", Path(tmp)), \
                patch.object(h, "ARCHIVES", (("a", 0, 2), ("b", 2, 4))):
            early = [row("old"+str(i), i) for i in range(4)]
            templates = [row("d"+str(i), i) for i in range(2)]
            for name, begin, block in (("a", 0, templates), ("b", 2, early[2:])):
                base = Path(tmp)/"results"/name
                dest = base/"inputs"/"one"/h.TRACE
                dest.parent.mkdir(parents=True)
                dest.write_bytes(h.matrix36.as_csv(block))
                sha = h.digest(dest)
                info = dict(trace_sha256=sha, jobs=2, source_begin=begin, source_end_exclusive=begin+2,
                            original_jobs_sha256=sha, raw_sha256=sha,
                            tick_ids_sha256=h.matrix36.fingerprint(h.matrix36.as_csv(early[:2])))
                h.write_json(base/"freeze.json", dict(inputs=dict(one=info), cells=1))
                h.write_json(base/"audit.json", dict(complete_matrix=True, freeze_sha256=h.digest(base/"freeze.json"),
                                                      runs=[dict(trace_sha256=sha)]))
            checked = h.archive_checks(early, templates, {"other"})
            self.assertEqual(list(checked), ["a", "b"])
            with self.assertRaisesRegex(ValueError, "repeated historical"):
                h.archive_checks(early, templates, {"old3"})
            with self.assertRaisesRegex(ValueError, "clock drift"):
                h.archive_checks(early[:2][::-1]+early[2:], templates, {"other"})
            dest.write_bytes(h.matrix36.as_csv(block[::-1]))
            with self.assertRaisesRegex(ValueError, "Changed archive"):
                h.archive_checks(early, templates, {"other"})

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
