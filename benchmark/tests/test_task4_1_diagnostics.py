import csv
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_1_diagnostics as d


def move(kind="grow", **kwargs):
    data = dict(round=1, step=2, kind=kind, donor="a", receiver="b", gpu="a100",
                source_gpu="a100" if kind == "grow" else "v100", cards=1, idle=0, gain=.01,
                budget_before=4096, budget_after=4095, local_budget=256)
    return dict(data, **kwargs)


def running(job, width=1):
    return dict(job=job, gpu="a100", nodes=[["node_01", width]], gpu_samples_per_s=7,
                effective_samples_per_s=6 if job == "b" else 7)


def gz(path, rows):
    with gzip.open(path, "wt", encoding="utf8") as out:
        for row in rows:
            print(json.dumps(row), file=out)


class DiagnosticTests(unittest.TestCase):
    def test_exact_intent_by_type_and_width(self):
        nodes = {"n": ("a100", 2), "m": ("a100", 2)}
        owners = d.after_owners({"n": ["a", "b"], "m": ["b", ""]}, nodes)
        self.assertTrue(d.decision(move(), owners, "reclaim", 2)["both_kept"])
        htc = d.decision(move("htc"), owners, "transfer", 1)
        self.assertEqual((htc["phase"], htc["donor_kept"], htc["receiver_kept"]), ("drain", True, False))
        owners["b"] = ("a100", 1)
        self.assertTrue(d.decision(move("htc"), owners, "transfer", 1)["both_kept"])
        owners["b"] = ("v100", 1)
        self.assertFalse(d.decision(move("htc"), owners, "transfer", 1)["receiver_kept"])
        self.assertFalse(d.decision(move(), {}, "transfer", 1)["both_kept"])
        with self.assertRaises(ValueError):
            d.after_owners({"n": ["b", ""], "m": ["b", ""]}, dict(nodes, n=("a10", 2)))
        for p, action in (("density", move()), ("reclaim", move("htc")), ("transfer", move(idle=1))):
            with self.subTest(p=p), self.assertRaises(ValueError):
                d.decision(action, owners, p, 2)

    def test_pair_denominators_and_zeros(self):
        grow = d.decision(move(), {"a": ("a100", 1), "b": ("a100", 2)}, "transfer", 2)
        htc = d.decision(move("htc", cards=2, idle=1), {"a": ("a100", 4), "b": ("a100", 2)}, "transfer", 2)
        events = [dict(grow, seed=1), dict(grow, seed=2), dict(htc, seed=2)]
        totals, windows = d.move_rows(events, "transfer", 30, [1, 2, 3])
        self.assertEqual((len(totals), len(windows)), (6, 18))
        first = totals[0]
        self.assertEqual((first["moves"], first["move_rounds"], first["donor_cards_released"],
                          first["target_shortfall"], first["rhd_debit"]), (3, 2, 4, 3, 3))
        self.assertAlmostEqual(first["both_kept_pct"], 200/3)
        self.assertEqual(first["receiver_kept_pct"], 100.)
        self.assertIsNone(windows[2]["both_kept_pct"])
        self.assertEqual(sum(x["moves"] for x in totals if x["phase"] == "drain"), 0)

    def test_exposure_first_grant_and_later_adjustment(self):
        rows = [dict(round=0, pending=["b"], running=[running("a", 2)]),
                dict(round=1, pending=[], running=[running("a"), running("b", 4)]),
                dict(round=2, pending=[], running=[])]
        jobs = {j: dict(jct_s=600, requested_gpus=n) for j, n in (("a", 2), ("b", 1))}
        args = rows, jobs, d.m.Cell(30, 3, 6, 4201, "reclaim"), 1, {1: [move()]}
        owners = {1: {"a": ("a100", 1), "b": ("a100", 4)}}
        hist, detail = d.inspect(*args, owners)
        self.assertFalse(detail[0]["both_kept"])
        self.assertEqual(hist["submission", "all"]["waiting"], 1)
        self.assertEqual(hist["drain", 1]["first_cards"], 4)
        self.assertEqual(hist["drain", 2]["first_grants"], 0)
        row = list(d.width_summary(hist, 30, "reclaim"))[4]
        self.assertEqual([row[k] for k in ("gpu_rounds", "mean_cards", "expanded", "shrunk", "host_limited")],
                         [5, 2.5, 1, 1, 1])
        owners[1]["b"] = ("a100", 2)
        with self.assertRaisesRegex(ValueError, "After slots"):
            d.inspect(*args, owners)

    def test_pinned_synthetic_stream(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            catalog = base/"catalog.json"
            rates = base/"gpu_rates.json"
            d.write_json(catalog, dict(cpu_per_gpu=[6], templates={"x": {"fractions": [[1.0]]}}))
            d.write_json(rates, {"m": {"1_a100_1_n_1_d": [7, 1]}})
            plan = dict(stage="stream", seeds=[4301], mixes=[30], cells=3, jobs=4,
                        policies=["share", "compact", "reclaim"], selection=dict(winner="reclaim"),
                        oracle=dict(catalog_sha256=d.digest(catalog), gpu_rates_sha256=d.digest(rates)))
            d.write_json(base/"freeze.json", plan)
            rows, files = [], {}
            for cell in d.m.cells(plan):
                path = d.m.folder(base, cell)
                path.mkdir(parents=True)
                spec = d.m.source(base, cell)/d.m.hold.SPEC
                spec.parent.mkdir(parents=True, exist_ok=True)
                d.write_json(spec, [{"a100": {"node_num": 1}}])
                t = {"share": 4, "compact": 3, "reclaim": 2}[cell.policy]
                jobs = [dict(job=j, model_key="m", template="x", input_iter=i, batch=4, arrive_round=0,
                             family="f", requested_gpus=1, k_samples_per_s=7, reference_seconds=5,
                             reference_device_key="a100", reference_source="s", jct_s=300*t, queue_s=0)
                        for i, j in enumerate("abcd", 1)]
                d.write_json(path/"jobs.json", jobs)
                intervals = [dict(round=i, pending=[], running=[running(j) for j in "abcd"]) for i in range(t)]
                gz(path/"rounds.jsonl.gz", intervals + [dict(round=t, pending=[], running=[])])
                manifest = dict(**cell._asdict(), rounds=1, topology_sha256=d.digest(spec))
                if cell.policy == "reclaim":
                    gz(path/"slots.jsonl.gz", [dict(round=1, after={"node_01": list("abcd")})])
                    d.write_json(path/"bridge.json", dict(arm=cell.policy, moves=[move()],
                                 events=dict(pair_commits=1, pair_cards=1, pair_grow=1)))
                    manifest.update(slots_sha256=d.digest(path/"slots.jsonl.gz"),
                                    bridge_sha256=d.digest(path/"bridge.json"))
                d.write_json(path/"run.json", manifest)
                files[path.name] = {k: d.digest(path/k) for k in ("jobs.json", "rounds.jsonl.gz", "run.json")}
                rows.append(dict(run=path.name, pair_commits=int(cell.policy == "reclaim"), slot_job_rounds=4*t,
                                 slot_gpu_rounds=4*t, rounds=t+1, scheduler_s=0.25))
            d.write_csv(base/"audit.csv", rows)
            sha = d.digest(base/"freeze.json")
            d.write_json(base/"audit.json", dict(complete_matrix=True, budget_violations=0, rate_mismatches=0,
                         csv_sha256=d.digest(base/"audit.csv"), files=files, freeze_sha256=sha))
            d.write_json(base/"analysis.json", dict(stage="stream", freeze_sha256=sha,
                                                    audit_sha256=d.digest(base/"audit.json")))
            with patch.object(d, "CATALOG", catalog), patch.object(d, "ORACLE", base):
                report = d.diagnose(base)
                self.assertEqual(len(report["output_sha256"]), 8)
                for name in ("sizes", "phase_pairs"):
                    with (base/(name+".csv")).open(encoding="utf8") as stream:
                        data = list(csv.DictReader(stream))
                    for ref, pct in (("share", 50.), ("compact", 100/3)):
                        self.assertAlmostEqual(sum(float(x["contribution_pp"]) for x in data
                                                   if x["control"] == ref), pct)
                with (base/"move_detail.csv").open(encoding="utf8") as stream:
                    event, = csv.DictReader(stream)
                self.assertEqual((event["phase"], event["both_kept"]), ("drain", "False"))
                gz(path/"slots.jsonl.gz", [])
                with self.assertRaisesRegex(ValueError, "Changed pair ledger"):
                    d.diagnose(base)
