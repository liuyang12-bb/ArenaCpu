"""Task 4.2 post-hoc accounting on synthetic, hash-pinned ledgers."""
import csv
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_2_diagnostics as d


def move(kind="swap", **kwargs):
    data = dict(round=1, kind=kind, donor="a", receiver="b", gpu="a40", source_gpu="a40" if kind == "grow" else "a10",
                cards=1, idle=0, gain=.02, budget_before=4096, budget_mid=4094 if kind == "swap" else 4096,
                budget_after=4093, saved_s=3.0, donor_saved_s=-6., receiver_saved_s=10.)
    return dict(data, **kwargs)


def fixture(base, catalog, rates):
    d.write_json(catalog, dict(cpu_per_gpu=[6], templates={"x": {"fractions": [[1.0]]}}))
    d.write_json(rates, {"m": {"1_a40_1_n_1_d": [7, 1]}})
    plan = dict(stage="stream", seeds=[4501], mixes=[30], cells=7, jobs=4,
                policies=[*d.CONTROLS, *d.m.ARMS], selection=dict(winner="burst"),
                oracle=dict(catalog_sha256=d.digest(catalog), gpu_rates_sha256=d.digest(rates)))
    d.write_json(base/"freeze.json", plan)
    rows, runs, files = [], [], {}
    for cell in d.m.cells(plan):
        path = d.m.folder(base, cell)
        path.mkdir(parents=True)
        spec = d.m.source(base, cell)/d.m.hold.SPEC
        spec.parent.mkdir(parents=True, exist_ok=True)
        d.write_json(spec, [{"a10": {"node_num": 1}, "a40": {"node_num": 1}}])
        t = {"share": 5, "compact": 4, "transfer": 3}.get(cell.policy, 2)
        jobs = [dict(job=j, model_key="m", template="x", input_iter=i, batch=4, arrive_round=0,
                     family="f", requested_gpus=1, k_samples_per_s=7, reference_seconds=5,
                     reference_device_key="a40", reference_source="s", jct_s=300*t, queue_s=0)
                for i, j in enumerate("abcd", 1)]
        d.write_json(path/"jobs.json", jobs)
        manifest = dict(**cell._asdict(), rounds=1, topology_sha256=d.digest(spec))
        swap = int(cell.policy == "burst")
        if cell.policy in d.ALLOWED:
            with gzip.open(path/"slots.jsonl.gz", "wt", encoding="utf8") as out:
                print(json.dumps(dict(round=1, after={"node_01": ["a", "c"], "node_02": ["b", "d"]})), file=out)
            events = dict(pair_commits=swap, pair_cards=swap, pair_swap=swap)
            d.write_json(path/"bridge.json", dict(arm=cell.policy, moves=[move()] if swap else [], events=events))
            manifest.update(slots_sha256=d.digest(path/"slots.jsonl.gz"), bridge_sha256=d.digest(path/"bridge.json"))
        d.write_json(path/"run.json", manifest)
        files[path.name] = {k: d.digest(path/k) for k in ("jobs.json", "run.json")}
        keys = dict(run=path.name, **cell._asdict())
        rows.append(dict(**keys, pair_commits=swap, pair_cards=swap, pair_grow=0, pair_htc=0, pair_swap=swap,
                         pair_rounds=swap, pair_budget_spent=3*swap, pair_commit_searches=2*swap,
                         pair_saved_s=3.*swap, burst_proposals=2*swap, burst_accepted=swap,
                         slot_job_rounds=4*t, slot_gpu_rounds=4*t, rounds=t+1, scheduler_s=.25))
        runs.append(dict(**keys, submission_rounds=1, submission_mean_running=4, submission_mean_waiting=0,
                         submission_gpu_hours=4/12, drain_rounds=t-1, drain_mean_running=4, drain_mean_waiting=0,
                         drain_gpu_hours=4*(t-1)/12))
    d.write_csv(base/"audit.csv", rows)
    d.write_csv(base/"runs.csv", runs)
    sha = d.digest(base/"freeze.json")
    d.write_json(base/"audit.json", dict(complete_matrix=True, budget_violations=0, rate_mismatches=0,
                 csv_sha256=d.digest(base/"audit.csv"), files=files, freeze_sha256=sha))
    d.write_json(base/"analysis.json", dict(stage="stream", freeze_sha256=sha,
                 output_sha256={"runs.csv": d.digest(base/"runs.csv")}, audit_sha256=d.digest(base/"audit.json")))
    return path


class Diagnostics42(unittest.TestCase):
    def test_two_migration_legs_and_unchanged_width(self):
        owners = {"a": ("a10", 1), "b": ("a40", 1)}
        event = d.decision(move(), owners, "swap", 2)
        self.assertTrue(event["both_kept"])
        self.assertEqual(event["phase"], "submission")
        owners["a"] = ("a40", 1)
        self.assertFalse(d.decision(move(), owners, "burst", 2)["donor_kept"])
        owners["a"] = ("a10", 2)
        self.assertFalse(d.decision(move(), owners, "burst", 2)["donor_kept"])
        result = d.pair_counts([dict(event, seed=1)], "swap")
        self.assertEqual((result["rhd_before_mid"], result["rhd_after_mid"], result["rhd_debit"]), (2, 1, 3))
        self.assertEqual((result["swap_cards_per_side"], result["donor_cards_released"]), (1, 0))
        self.assertEqual(result["other_saved_s"], -1.)
        with self.assertRaisesRegex(ValueError, "budget"):
            d.decision(move(budget_mid=4092), owners, "swap", 2)

    def test_legacy_transfer_and_empty_rates(self):
        action = move("grow")
        for k in ("budget_mid", *d.SAVINGS):
            del action[k]
        event = d.decision(action, {"a": ("a40", 1), "b": ("a40", 2)}, "transfer", 1)
        self.assertTrue(event["both_kept"])
        rows = list(d.move_rows([dict(event, seed=1)], "transfer", 30))
        self.assertEqual(len(rows), 8)
        self.assertIsNone(rows[0]["both_kept_pct"])
        self.assertEqual(rows[4]["both_kept_pct"], 100.)
        self.assertEqual(rows[4]["donor_cards_released"], 1)
        self.assertIsNone(rows[4]["saved_s"])
        self.assertIsNone(rows[4]["positive_forecasts"])

    def test_policy_specific_time_gate(self):
        owners = {"a": ("a40", 1), "b": ("a40", 1)}
        action = move("htc", saved_s=-.5)
        self.assertTrue(d.decision(action, owners, "cross", 2)["both_kept"])
        d.decision(move(saved_s=0.), owners, "swap", 2)
        for policy in ("burst", "balance"):
            for seconds in (0., -.5, float("nan")):
                with self.assertRaisesRegex(ValueError, "time forecast"):
                    d.decision(move(saved_s=seconds), owners, policy, 2)
        for policy, kind in (("cross", "swap"), ("swap", "grow"), ("transfer", "swap")):
            with self.assertRaisesRegex(ValueError, "Invalid pair"):
                d.decision(move(kind), owners, policy, 2)

    def test_exposure_rounding_and_queue(self):
        ledger = dict(submission_rounds=3, submission_mean_running=2/3, submission_mean_waiting=1/3,
                      submission_gpu_hours=2/12, drain_rounds=0, drain_mean_running="", drain_mean_waiting="",
                      drain_gpu_hours=0)
        jobs = {"x": dict(arrive_round=0, jct_s=900, queue_s=300)}
        audit = dict(slot_job_rounds=2, slot_gpu_rounds=2)
        self.assertEqual(d.exposure(ledger, jobs, 3, audit)["submission"]["waiting"], 1)
        with self.assertRaisesRegex(ValueError, "Fractional"):
            d.exposure(dict(ledger, submission_mean_waiting=.333), jobs, 3, audit)
        with self.assertRaisesRegex(ValueError, "Exposure mismatch"):
            d.exposure(ledger, jobs, 3, dict(audit, slot_gpu_rounds=1))

    def test_full_synthetic_matrix_and_stale_ledgers(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            catalog = base/"catalog.json"
            last = fixture(base, catalog, base/"gpu_rates.json")
            with patch.object(d, "CATALOG", catalog), patch.object(d, "ORACLE", base):
                report = d.diagnose(base)
                self.assertEqual(report["winner"], "burst")
                tables = {}
                for name, sha in report["output_sha256"].items():
                    self.assertEqual(d.digest(base/name), sha)
                    with (base/name).open(encoding="utf8") as stream:
                        tables[name] = list(csv.DictReader(stream))
                self.assertEqual(len(tables["actions.csv"]), 7)
                self.assertEqual(tables["actions.csv"][-1]["burst_accepted"], "1")
                self.assertEqual(len(tables["moves.csv"]), 40)
                self.assertEqual(tables["moves.csv"][-1]["both_kept_pct"], "100.0")
                for name in ("phase_pairs.csv", "sizes.csv"):
                    for ref, pct in (("share", 60.), ("compact", 50.), ("transfer", 100/3)):
                        self.assertAlmostEqual(sum(float(x["contribution_pp"]) for x in tables[name]
                                                   if x["control"] == ref), pct)
                (last/"slots.jsonl.gz").write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "Changed decision"):
                    d.diagnose(base)
                (base/"runs.csv").write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "Changed or incomplete"):
                    d.diagnose(base)
