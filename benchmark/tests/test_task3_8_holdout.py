"""Disjoint-window, control-only dispatch and independent input verification tests."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_8_holdout as h


def trace():
    return [dict(job_id=str(i), submission_time=str(i+2000), duration="600", num_gpu="1",
                 deadline=str(i+2300)) for i in range(7231)]


class Holdout38(unittest.TestCase):
    def test_exact_source_range_and_control_paths(self):
        raw = trace()
        with patch.object(h.audit37.primary, "source_rows", lambda p: raw if p.name == h.CLOCK else []):
            samples = list(h.windows(Path(".")))
        self.assertEqual([i for i, _ in samples], list(range(3801, 3809)))
        self.assertEqual([row for _, jobs in samples for row in jobs], raw[3328:4608])
        self.assertTrue(all(len(jobs) == 160 for _, jobs in samples))
        self.assertEqual(set(h.CELLS), {(m, 3, 6, False, s, p) for m in (30, 90)
                         for s in range(3801, 3809) for p in ("share", "preview")})
        self.assertEqual(len({h.inputs(h.BASE, c) for c in h.CELLS}), 16)
        self.assertEqual(len({h.folder(h.BASE, c) for c in h.CELLS}), 32)
        first = h.Cell(90, 3, 6, False, 3801, "share")
        self.assertEqual(h.inputs(h.BASE, first), h.BASE/"inputs/m90_l3_s3801")
        self.assertEqual(h.folder(h.BASE, first), h.BASE/"runs/m90_l3_c6_free_s3801_share")

    def test_reject_reused_identity_or_invalid_source_clock(self):
        for change in (dict(job_id="3327"), dict(job_id="3600"), dict(job_id="outside"),
                       dict(duration="0"), dict(submission_time="1"), dict(num_gpu="8")):
            raw = trace()
            raw[3328].update(change)
            with self.subTest(change=change), patch.object(h.audit37.primary, "source_rows",
                    lambda p: raw if p.name == h.CLOCK else [dict(job_id="outside")]):
                with self.assertRaises(ValueError):
                    list(h.windows(Path(".")))

    def test_independent_host_label_and_work_check(self):
        from test_task3_7_audit import oracle
        nodes, rates = oracle()
        block = trace()[3328:3488]
        with TemporaryDirectory() as tmp, patch.object(h, "windows", return_value=[(3801, block)]), \
                patch.object(h.audit37, "check_topology", return_value=nodes):
            base = Path(tmp)
            plan = {"inputs": {}}
            meta = dict(trace_hashes=dict(philly="raw"), topology_sha256="original")
            for mix in h.MIXES:
                dest = h.inputs(base, h.Cell(mix, 3, 6, False, 3801, "share"))
                dest.mkdir(parents=True)
                jobs, labels, length, *_ = h.old.generate(block, 3801, mix, 3, dict(nodes.values()), rates)
                (dest/h.TRACE).write_bytes(h.old.as_csv(jobs))
                h.write_json(dest/"labels.json", labels)
                h.write_json(dest/h.SPEC, [])
                plan["inputs"][dest.name] = dict(
                    trace_sha256=h.digest(dest/h.TRACE), topology_sha256=h.digest(dest/h.SPEC),
                    labels_sha256=h.digest(dest/"labels.json"), rounds=length)
            args = base, base, meta, "freeze", rates, plan
            sources = h.check_inputs(*args)
            self.assertEqual(sources[90, 3, 3801][2], sources[30, 3, 3801][2])
            for mix, expected in ((90, 144), (30, 48)):
                self.assertEqual(sum(r["num_gpu"] == "1" for r in sources[mix, 3, 3801][0]), expected)
            h.write_json(dest/"labels.json", {**labels, "3328": "invalid"})
            with self.assertRaisesRegex(ValueError, "Invalid labels"):
                h.check_inputs(*args)
            jobs[0]["num_iteration"] += 1
            (dest/h.TRACE).write_bytes(h.old.as_csv(jobs))
            with self.assertRaisesRegex(ValueError, "Invalid synthetic jobs"):
                h.check_inputs(*args)

    def test_resume_refuses_partial_controls_and_ignores_probes(self):
        with TemporaryDirectory() as tmp, patch.object(h, "verify"), patch.object(h.subprocess, "run") as run, \
                redirect_stdout(io.StringIO()):
            base = Path(tmp)
            h.write_json(base/"freeze.json", {})
            (base/"probes").mkdir()
            marker = base/"probes/test.txt"
            marker.write_text("untouched")
            path = h.folder(base, h.CELLS[0])
            path.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Partial"):
                h.launch(base, base, 2, True)
            run.assert_not_called()
            h.write_json(path/"schedule.json", {})
            h.write_json(path/"run.json", dict(freeze_sha256=h.digest(base/"freeze.json")))
            h.launch(base, base, 2, True)
            self.assertEqual(run.call_count, 31)
            indices = set()
            for call in run.call_args_list:
                cmd = call.args[0]
                indices.add(int(cmd[cmd.index("--index")+1]))
                self.assertEqual(call.kwargs["stdout"], h.subprocess.DEVNULL)
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    self.assertEqual(call.kwargs["env"][key], "1")
            self.assertEqual(indices, set(range(1, 32)))
            self.assertEqual(marker.read_text(), "untouched")


if __name__ == "__main__":
    unittest.main()
