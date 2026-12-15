"""Negative controls for the independent Task 3.8 execution ledger."""
from collections import namedtuple
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import task3_8_audit as audit
from task2_8_prepare import write_json


CATALOG = dict(cpu_per_gpu=[1, 2, 3, 4], ram_gb_per_gpu=[62.5, 125],
               templates={"low_sensitivity": dict(fractions=[[.2, .3], [.5, .6], [.65, .75], [1., 1.]])})
NODES = {"n1": ("a40", 2), "n2": ("a40", 2)}
RATES = {"bert_1B_2": {"1_a40_1_n_1_d": (2., True), "1_a40_1_n_2_d": (3., True),
                       "2_a40_2_n_2_d": (4., False)}}
Cell = namedtuple("Cell", "mix load cpu seed policy")
ORIGIN = 101


def jobs():
    def task(name, arrival, steps, finish, queue, changes):
        return dict(job=name, arrive_round=arrival, batch=2, model_key="bert_1B_2", input_iter=steps,
                    family="bert", requested_gpus=1, k_samples_per_s=2.2, reference_seconds=steps,
                    reference_device_key="1_a40_1_n_1_d", reference_source="requested_official_exact",
                    template="low_sensitivity", remaining_iterations=0, debt_s=0, changes=changes,
                    rate_iterations_per_s=1., start_time_s=ORIGIN+300*arrival,
                    completion_time_s=ORIGIN+300*finish, queue_s=queue, jct_s=(finish-arrival)*300)
    return {"a": task("a", 0, 600, 4, 300, 2), "b": task("b", 1, 5, 2, 0, 1)}


def entry(name, steps, changed=True):
    return dict(job=name, remaining_iterations=steps, gpu="a40", gpu_samples_per_s=2.,
                effective_samples_per_s=2., changed=changed, evidence="exact", nodes=[["n1", 1, 12., 125.]])


def rounds():
    # A pays for its first start and its restart after one paused interval.
    active = [entry("a", 600), entry("b", 5), entry("a", 310), entry("a", 20, False)]
    return [dict(round=i, interval_start_s=ORIGIN+300*i, pending=["a"] if i == 1 else [], running=[r])
            for i, r in enumerate(active)]


def verify(records, tasks=None):
    return audit.ledger(records, tasks or jobs(), ORIGIN, NODES, RATES, CATALOG, 6, "joint")


def check(entries, policy="joint"):
    return audit.resources(entries, jobs(), NODES, RATES, CATALOG, 6, policy)


def metrics():
    return dict(rounds=4, submitted=2, completed=2, stop_reason="drained", mean_jct_s=750,
                p95_jct_s=1200, mean_queue_s=150, gpu_rounds_by_lookup={"exact": 4},
                jobs=2, queued=1, changes=3, makespan_s=1200, charge_s=30, p95_queue_s=300,
                max_queue_s=300, schedule_mean_wall_s=.02, schedule_total_wall_s=.08)


class Audit38(unittest.TestCase):
    def test_restart_charge_queue_and_work(self):
        stats = verify(rounds())
        self.assertEqual((stats["charge_s"], stats["changes"], stats["queued_job_rounds"]), (30, 3, 1))
        self.assertEqual(stats["work_iterations"], 605)
        self.assertEqual(stats["gpu_rounds_by_lookup"], {"exact": 4})
        audit.check_metrics(metrics(), jobs(), stats)
        for key in ("rounds", "submitted", "mean_jct_s", "p95_jct_s", "mean_queue_s", "gpu_rounds_by_lookup",
                    "charge_s", "makespan_s", "schedule_total_wall_s", "queued"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check_metrics(dict(metrics(), **{key: 0}), jobs(), stats)

    def test_reject_truncated_or_late_log(self):
        with self.assertRaisesRegex(ValueError, "Incomplete drain"):
            verify(rounds()[:-1])
        with self.assertRaisesRegex(ValueError, "Extra round"):
            verify(rounds() + [dict(round=4, interval_start_s=1301, running=[], pending=[])])
        invalid = rounds()
        invalid[1]["interval_start_s"] -= 1
        with self.assertRaisesRegex(ValueError, "clock"):
            verify(invalid)

    def test_reject_changed_work_charges_and_clocks(self):
        for t, key, value in ((0, "changed", False), (2, "changed", False), (3, "changed", True),
                              (2, "remaining_iterations", 300), (3, "nodes", [["n2", 1, 12., 125.]])):
            invalid = rounds()
            invalid[t]["running"][0][key] = value
            with self.subTest(key=key, t=t), self.assertRaises(ValueError):
                verify(invalid)
        for k in ("start_time_s", "queue_s", "jct_s", "completion_time_s", "changes", "rate_iterations_per_s"):
            bad = jobs()
            bad["a"][k] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                verify(rounds(), bad)

    def test_reject_missing_duplicate_or_wrong_round(self):
        for t, value in ((0, ["b"]), (1, []), (1, ["a", "a"]), (2, ["a"]), (3, ["b"])):
            invalid = rounds()
            invalid[t]["pending"] = value
            with self.subTest(t=t, value=value), self.assertRaises(ValueError):
                verify(invalid)

    def test_budget_checks_and_per_card_shares(self):
        group = [entry("a", 300), entry("b", 50)]
        with self.assertRaisesRegex(ValueError, "Overcommitted"):
            check(group)
        for j in group:
            j["nodes"] = [["n1", 1, 6, 62.5]]
        check(group, "shared")
        group[0]["nodes"][0][2] = 5
        check(group, "fixed_ram")
        with self.assertRaisesRegex(ValueError, "shared CPU"):
            check(group, "gpu")
        under = entry("a", 300)
        under["nodes"][0][3] = 62.5
        with self.assertRaisesRegex(ValueError, "shared RAM"):
            check([under], "fixed_ram")
        for col, value in ((1, 0), (2, .99), (3, 62.49), (2, float("nan"))):
            bad = entry("a", 300)
            bad["nodes"][0][col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                check([bad])

    def test_host_bottleneck_and_profile_evidence(self):
        raw = entry("a", 300)
        raw.update(nodes=[["n1", 2, 12, 125], ["n2", 2, 2, 125]], gpu_samples_per_s=4.,
                   effective_samples_per_s=1.76, evidence="native_fallback")
        _, service = check([raw])
        self.assertAlmostEqual(service["a"], 1.76)
        with self.assertRaisesRegex(ValueError, "fixed GPU count"):
            check([raw], "fixed_width")
        for field, value in (("gpu_samples_per_s", 3.), ("effective_samples_per_s", 4.), ("evidence", "exact"),
                             ("nodes", [["n1", 1, 6, 62.5], ["n2", 1, 6, 62.5]])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check([dict(raw, **{field: value})])
        with self.assertRaisesRegex(ValueError, "fixed GPU type"):
            altered = jobs()
            altered["a"]["reference_device_key"] = "1_a10_1_n_1_d"
            audit.resources([raw], altered, NODES, RATES, CATALOG, 6, "fixed_type")

    def test_labels_and_jobs_cannot_change(self):
        original = jobs()
        rows = list(deepcopy(original).values())
        self.assertEqual(audit.same_inputs(rows, original), original)
        with self.assertRaisesRegex(ValueError, "population"):
            audit.same_inputs(rows + rows[:1], original)
        rows[0]["template"] = "cpu_sensitive"
        with self.assertRaisesRegex(ValueError, "Changed input"):
            audit.same_inputs(rows, original)

    def test_large_placement_cost_is_capped_at_40_seconds(self):
        nodes = {f"n{i}": ("a40", 2) for i in range(4)}
        placement = [[name, 2, 12., 125.] for name in nodes]
        raw = dict(entry("a", 1040), nodes=placement, gpu_samples_per_s=8., effective_samples_per_s=8.)
        rates = {"bert_1B_2": {"4_a40_4_n_2_d": (8., True)}}
        row = dict(round=0, interval_start_s=ORIGIN, pending=[], running=[raw])
        item = dict(jobs()["a"], input_iter=1040, completion_time_s=ORIGIN+300,
                    jct_s=300, queue_s=0, changes=1, rate_iterations_per_s=4.)
        stats = audit.ledger([row], {"a": item}, ORIGIN, nodes, rates, CATALOG, 6, "joint")
        self.assertEqual((stats["charge_s"], stats["gpu_rounds"]), (40, 8))

    def test_host_supply_uses_lower_grid_not_rounding(self):
        job = jobs()["a"]
        self.assertAlmostEqual(audit.host_rate(job, [["n1", 1, 2.99, 124.99]], CATALOG), 2.2*.5)
        self.assertAlmostEqual(audit.host_rate(job, [["n1", 1, 3., 125]], CATALOG), 2.2*.75)

    def test_changed_control_files_are_rejected(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            cell = audit.archive.Cell(90, 3, 6, False, 3701, "share")
            path = audit.archive.folder(base, cell)
            for name in audit.PINNED:
                write_json(path/name, {})
            hashes = {name: audit.digest(path/name) for name in audit.PINNED}
            write_json(path/"jobs.json", {"jobs": "different"})
            with self.assertRaisesRegex(ValueError, "changed Task 3.7 artifacts"):
                audit.baseline_run(base, cell, {path.name: dict(artifact_sha256=hashes)}, None, None)

    def test_audited_cache_rechecks_raw_reports(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"trial"
            cell = Cell(90, 3, 6, 3701, "joint")
            stamp = dict(trace_sha256="trace", topology_sha256="cluster", labels_sha256="labels",
                         rounds=2, ram=62.5, supply=1.1)
            orig = SimpleNamespace(jobs=jobs(), manifest=stamp, origin=ORIGIN, name="control")
            data = dict(**cell._asdict(), **stamp, origin=ORIGIN, freeze_sha256="freeze", wall_seconds=.20,
                        planner_stats=dict(solves=3))
            write_json(path/"run.json", data)
            write_json(path/"metrics.json", metrics())
            write_json(path/"jobs.json", list(jobs().values()))
            with gzip.open(path/"rounds.jsonl.gz", "wt") as f:
                for r in rounds():
                    print(json.dumps(r), file=f)
            args = ((cell, path, orig, NODES), Path(tmp)/"cache", "freeze", RATES, CATALOG, False)
            row = audit.validate(*args)
            self.assertEqual(audit.validate(*args), row)
            self.assertEqual(len(row["files"]), 4)
            write_json(path/"metrics.json", dict(metrics(), p95_jct_s=10))
            with self.assertRaisesRegex(ValueError, "p95_jct_s"):
                audit.validate(*args)
            write_json(path/"run.json", dict(data, topology_sha256="new"))
            with self.assertRaisesRegex(ValueError, "topology_sha256"):
                audit.validate(*args)

    def test_planned_rejects_partial_or_extra_directory(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            initial = audit.matrix.CELLS[0]
            path = audit.matrix.folder(base, initial)
            write_json(path/"metrics.json", {})
            self.assertEqual(audit.planned(audit.matrix, base, True), {path: initial})
            with self.assertRaisesRegex(ValueError, "Missing diagnostic"):
                audit.planned(audit.matrix, base, False)
            (base/"runs"/"renamed").mkdir()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                audit.planned(audit.matrix, base, True)


if __name__ == "__main__":
    unittest.main()
