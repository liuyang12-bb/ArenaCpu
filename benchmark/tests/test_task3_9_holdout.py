"""Isolation, immutable control code and per-worker slot capture for the Task 3.9 holdout."""
from contextlib import contextmanager, redirect_stdout
import gzip
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_9_holdout as h
from test_task3_8_holdout import trace


class Holdout39(unittest.TestCase):
    def test_strict_window_and_single_control(self):
        raw = trace()
        with patch.object(h.audit37.primary, "source_rows", lambda p: raw if p.name == h.CLOCK else []):
            windows = list(h.windows(Path(".")))
        self.assertEqual([k for k, _ in windows], list(range(3901, 3909)))
        self.assertEqual([r for _, block in windows for r in block], raw[4608:5888])
        self.assertTrue(all(len(block) == 160 for _, block in windows))
        self.assertEqual(set(h.CELLS), {(mix, 3, 6, False, seed, "share")
                                       for mix in (90, 30) for seed in range(3901, 3909)})
        self.assertEqual(len({h.inputs(h.BASE, c) for c in h.CELLS}), 16)
        self.assertEqual(len({h.folder(h.BASE, c) for c in h.CELLS}), 16)
        self.assertEqual(h.folder(h.BASE, h.CELLS[0]), h.BASE/"runs/m90_l3_c6_free_s3901_share")

    def test_previous_holdout_and_outside_trace_overlap(self):
        for change in (dict(job_id="4607"), dict(job_id="2500"), dict(job_id="4701"), dict(job_id="prior"),
                       dict(duration="0"), dict(submission_time="4"), dict(num_gpu="8")):
            raw = trace()
            raw[4608].update(change)
            with self.subTest(change=change), patch.object(h.audit37.primary, "source_rows",
                    lambda p: raw if p.name == h.CLOCK else [dict(job_id="prior")]):
                with self.assertRaises(ValueError):
                    list(h.windows(Path(".")))

    def test_reused_matrix_is_scoped_and_code_is_pinned(self):
        original = h.prior.windows, h.prior.CELLS, h.prior.SEEDS, h.prior.END
        archived = h.read_json(h.prior.BASE/"freeze.json")
        source_code = h.audit37.code

        def build(*args):
            self.assertIs(h.prior.windows, h.windows)
            self.assertEqual((h.prior.CELLS, h.prior.SEEDS, h.prior.END), (h.CELLS, h.SEEDS, h.END))
            return {name: archived[name] for name in
                    ("holdout_sha256", "versions", "previous_freeze_sha256", "oracle", "source_sha256")}

        with patch.object(h.prior, "build", build), patch.object(h.audit37, "code",
                lambda name: "trace" if name == "task3_9_trace" else source_code(name)):
            plan = h.build(h.BASE, h.ARENA)
        self.assertEqual(original, (h.prior.windows, h.prior.CELLS, h.prior.SEEDS, h.prior.END))
        self.assertEqual(plan["trace39_sha256"], "trace")
        self.assertEqual(plan["holdout_sha256"], source_code("task3_9_holdout"))
        self.assertEqual(plan["holdout38_freeze_sha256"], h.digest(h.prior.BASE/"freeze.json"))

    def test_capture_is_inside_only_the_selected_worker_and_rejects_drift(self):
        sequence = []

        @contextmanager
        def capture(path):
            sequence.append(("before", path))
            yield
            sequence.append(("after", path))

        def run(*args):
            sequence.append(("run", args))

        modules = dict(task3_7_run=SimpleNamespace(replay=run), task3_9_trace=SimpleNamespace(capture=capture))
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            base = Path(tmp)
            h.write_json(base/"freeze.json", dict(holdout_sha256=h.digest(Path(h.__file__)), trace39_sha256="ok"))
            sha = h.digest(base/"freeze.json")
            with patch.object(h.audit37, "code", return_value="changed"), self.assertRaisesRegex(ValueError, "drift"):
                h.replay_one(base, h.ARENA, 1, sha)
            self.assertFalse(sequence)
            with patch.object(h.audit37, "code", return_value="ok"):
                h.replay_one(base, h.ARENA, 1, sha)
            path = h.folder(base, h.CELLS[1])
            self.assertEqual(sequence, [("before", path), ("run", (base, h.ARENA, h.CELLS[1], sha)),
                                        ("after", path)])

    def test_dispatch_all_workers_without_touching_other_directories(self):
        with TemporaryDirectory() as tmp, patch.object(h, "verify"), patch.object(h.subprocess, "run") as run, \
                redirect_stdout(io.StringIO()):
            base = Path(tmp)
            h.write_json(base/"freeze.json", {})
            (base/"probes").mkdir()
            h.launch(base, h.ARENA, 2, False)
            indices = set()
            for c in run.call_args_list:
                cmd = c.args[0]
                indices.add(int(cmd[cmd.index("--index")+1]))
                self.assertIn("one", cmd)
                self.assertEqual(c.kwargs["stdout"], h.subprocess.DEVNULL)
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    self.assertEqual(c.kwargs["env"][k], "1")
            self.assertEqual(run.call_count, 16)
            self.assertEqual(indices, set(range(16)))
            self.assertEqual(list((base/"probes").iterdir()), [])
            h.folder(base, h.CELLS[0]).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Partial"):
                h.launch(base, h.ARENA, 2, True)

    def test_slot_digest_requires_nonempty_complete_stream(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/h.SLOTS
            path.write_bytes(gzip.compress(b" \n"))
            with self.assertRaisesRegex(ValueError, "Empty decision"):
                h.slot_digest(path)
            data = gzip.compress(b'{"round":0}\n')
            path.write_bytes(data)
            self.assertEqual(h.slot_digest(path), h.digest(path))
            path.write_bytes(data[:-1])
            with self.assertRaises(EOFError):
                h.slot_digest(path)


if __name__ == "__main__":
    unittest.main()
