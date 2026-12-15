from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_4_audit as audit


class Task44Audit(TestCase):
    def test_slot_pin_must_describe_closed_gzip(self):
        info = dict(slots_sha256="closed", switches=dict(resource=True, arrival=True, restart=True,
                                                        active_cpu=False, active_cache=True))
        files = {"slots.jsonl.gz":"closed"}
        audit.recorded_switches(info, "no_cpu", files)
        with self.assertRaisesRegex(ValueError, "Slot digest"):
            audit.recorded_switches(info | {"slots_sha256":"open"}, "no_cpu", files)
        with self.assertRaisesRegex(ValueError, "switches"):
            audit.recorded_switches(info, "no_cache", files)

    def test_cache_rejects_changed_files_and_counters(self):
        cell = audit.m.Cell(30, 3, 6, 4601, "resource")
        base = audit.m.BASE
        row = {"run":audit.m.folder(base,cell).name, "policy":cell.policy, "seed":cell.seed, "rounds":200}
        data = dict(context={}, files={"slots":"v1"}, row=row)
        def cache():
            return dict(data, checksum=audit.checksum(data))
        with patch.object(Path, "is_file", return_value=True), patch.object(audit, "write_json"), \
                patch.object(audit, "read_json") as read, patch.object(audit, "fingerprints") as pins, \
                patch.object(audit, "inspect", return_value=(row,data["files"])) as inspect:
            read.return_value = cache()
            pins.return_value = data["files"]
            audit.checked(cell, base, {}, {}, True)
            inspect.assert_not_called()
            read.return_value = cache()
            pins.return_value = {"slots":"v2"}
            audit.checked(cell, base, {}, {}, True)
            inspect.assert_called_once()
            pins.return_value = data["files"]
            read.return_value = cache() | {"row": row | {"rounds":1}}
            audit.checked(cell, base, {}, {}, True)
            self.assertEqual(inspect.call_count, 2)

    def test_reconstruct_raw_order_with_ties_and_host_limits(self):
        rates = {"x": {"1_a100_1_n_1_d": [10., True]}}
        catalog = dict(cpu_per_gpu=[6], templates={"cpu":{"fractions":[[.5]]}})
        def job(t, work, k):
            return dict(arrive_round=t, model_key="x", template="cpu", input_iter=work, batch=1,
                        requested_gpus=1, k_samples_per_s=k)
        jobs = {"job_003": job(0, 40, 50), "job_002": job(0, 20, 10),
                "job_004": job(1, 5, 10), "job_001": job(0, 10, 2)}
        a,b,c,d = sorted(jobs)
        trace = [dict(round=0, before=[a,b,c], after=[b,c,a]), dict(round=1, before=[d], after=[d])]
        self.assertEqual(audit.arrivals(jobs, rates, catalog, True, trace), (2, 1))
        with self.assertRaises(ValueError):
            audit.arrivals(jobs, rates, catalog, False, trace)
        trace[0]["after"] = [c,b,a]
        with self.assertRaises(ValueError):
            audit.arrivals(jobs, rates, catalog, True, trace)
        trace[0]["after"] = [a,b,c]
        self.assertEqual(audit.arrivals(jobs, rates, catalog, False, trace), (2, 0))
        with self.assertRaises(ValueError):
            audit.arrivals(jobs, rates, catalog, False, trace[:1])

    def test_first_gpu_change_is_distinct_from_runtime_and_resume(self):
        nodes = {"A":("a100", 2), "V":("v100", 1)}
        job = {"j":{"reference_device_key":"1_v100_1_n_1_d"}}
        empty = {"A":["",""], "V":[""]}
        wide = {"A":["j","j"], "V":[""]}
        narrow = {"A":["j",""], "V":[""]}
        v = {"A":["",""], "V":["j"]}
        visits = [empty, wide, narrow, v, empty, wide]
        events = [dict(before=x, after=y) for x,y in zip(visits, visits[1:])]
        self.assertEqual(audit.device_changes(events, nodes, job),
                         dict(first_type_changes=1, running_type_changes=1, resume_type_changes=1))
        with self.assertRaises(ValueError):
            audit.device_changes([], nodes, job)

    def test_single_axis_ablation_does_not_disable_other_axis(self):
        stats = dict(cpu_changed_job_rounds=1, ram_changed_job_rounds=0)
        audit.switches("no_cache", stats)
        for mode in ("no_cpu", "no_host"):
            with self.assertRaises(ValueError):
                audit.switches(mode, stats)
        stats.update(cpu_changed_job_rounds=0, ram_changed_job_rounds=2)
        audit.switches("no_cpu", stats)
        for mode in ("no_cache", "no_host"):
            with self.assertRaises(ValueError):
                audit.switches(mode, stats)
        stats["ram_changed_job_rounds"] = 0
        audit.switches("no_host", stats)

    def test_forbidden_actions(self):
        groups = {
            "no_cross": dict(pair_htc=0, pair_swap=0, running_type_changes=0),
            "no_transfer": dict(pair_trials=0, pair_commits=0),
            "no_preview": dict(preview_node_plans=0, nominal_previews=4, preview_candidates=4,
                               nominal_layouts=6, pair_trials=4, pair_commits=2)}
        for mode, stats in groups.items():
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    audit.switches(mode, stats)
                stats["ablate_"+mode] = 1
                audit.switches(mode, stats)
                for key in (set(stats) - {"pair_commits","pair_trials"} if mode=="no_preview"
                            else set(stats)):
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        audit.switches(mode, stats | {key:stats[key]+1})

    def test_partial_matrix_not_certified(self):
        plan = dict(seeds=list(audit.m.SEEDS), policies=list(audit.m.A))
        with patch.object(audit.m, "verify", return_value=plan), self.assertRaises(ValueError):
            audit.audit(Path("missing"), Path("arena"), 1)
