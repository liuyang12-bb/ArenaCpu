"""Task 4.0 paired windows, submission occupancy and drain accounting."""
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import digest, write_json
from task3_1_analysis import Run
import task4_0_analysis as analysis


LABELS = dict(mix=30, load=3, cpu=6)
PLAN = dict(seeds=[1, 2, 3, 4], mixes=[30], jobs=2, capacity=4, stage="stream",
            policies=["share", "native", "new"], primary=dict(**LABELS, policy="new", control="share"))


def fixture(policy, seed, duration=None, queue=(0, 0), submitted=2):
    base = {"share": 1500 if seed%2 else 3000, "native": 1500, "new": 1200,
            "short": 1200, "marginal": 900, "joint": 1500, "compact": 1800}
    duration = duration or [base[policy]]*2
    manifest = dict(**LABELS, policy=policy, seed=seed, rounds=submitted, trace_sha256="t", labels_sha256="l",
                    topology_sha256="g", origin=300)
    jobs = {}
    for i, width in enumerate((1, 2)):
        uid = f"job_{i}"
        jobs[uid] = dict(job=uid, arrive_round=0, batch=64, model_key="moe", family="moe",
                         requested_gpus=width, input_iter=100, k_samples_per_s=10, reference_seconds=800,
                         reference_device_key="1_a100", reference_source="requested_official_exact",
                         template="cpu_sensitive", remaining_iterations=0, changes=1,
                         jct_s=duration[i], queue_s=queue[i], start_time_s=300+queue[i],
                         completion_time_s=300+duration[i])
    rows, gpu = [], 0
    for t in range(0, max(max(duration), 300*submitted)+300, 300):
        running, pending = [], []
        for uid, job in jobs.items():
            if t < job["queue_s"]:
                pending.append(uid)
            elif t < job["jct_s"]:
                cards = job["requested_gpus"]
                gpu += cards
                running.append(dict(job=uid, nodes=[["node", cards]], gpu="a100",
                                    effective_samples_per_s=100, gpu_samples_per_s=100))
        rows.append(dict(round=t//300, interval_start_s=300+t, running=running, pending=pending))
    metrics = dict(rounds=len(rows), stop_reason="drained", submitted=2, completed=2, gpu_rounds_by_lookup={"exact": gpu})
    return Run(f"run_{seed}_{policy}", manifest, metrics, jobs, 300), rows


def windows():
    groups = {}
    for seed in PLAN["seeds"]:
        group = groups[seed] = {}
        for policy in PLAN["policies"]:
            run, rows = fixture(policy, seed)
            analysis.account(run, rows, 4)
            group[policy] = run
    return groups


class Analysis40(unittest.TestCase):
    def test_cutoff_counted_as_submission_and_sentinel_excluded(self):
        run, rows = fixture("share", 1, (600, 1200), (0, 300))
        data = analysis.phases(analysis.account(run, rows, 4))
        self.assertEqual(data["submission_rounds"], 2)
        self.assertEqual(data["submission_mean_inflight"], 2)
        self.assertEqual(data["submission_mean_running"], 1.5)
        self.assertEqual(data["submission_mean_waiting"], .5)
        self.assertEqual(data["submission_completed_pct"], 50)
        self.assertEqual(data["submission_assigned_pct"], 50)
        self.assertEqual(data["drain_rounds"], 2)
        self.assertEqual(data["drain_mean_running"], 1)
        self.assertEqual(data["drain_assigned_pct"], 50)
        self.assertEqual(data["drain_gpu_hours"], 4/12)
        self.assertEqual(data["submission_mean_jct_s"] + data["drain_mean_jct_s"], 900)

    def test_empty_drain_and_idle_submission_slots(self):
        run, rows = fixture("share", 1, (300, 300))
        data = analysis.phases(analysis.account(run, rows, 4))
        self.assertEqual(data["submission_mean_inflight"], 1)
        self.assertEqual(data["submission_completed_pct"], 100)
        self.assertEqual(data["drain_rounds"], 0)
        self.assertIsNone(data["drain_assigned_pct"])
        self.assertIsNone(data["drain_mean_inflight"])
        self.assertEqual(data["drain_completed_pct"], 0)

    def test_paired_four_window_intervals_and_controls(self):
        result = analysis.analyze_group(LABELS, windows(), PLAN)
        self.assertEqual((len(result["runs"]), len(result["pairs"])), (12, 12))
        table = {(r["policy"], r["control"]):r for r in result["summary"]}
        row = table["new", "share"]
        self.assertEqual((row["jobs"], row["faster"], row["slower"]), (8, 8, 0))
        self.assertTrue(row["descriptive_intervals"])
        self.assertAlmostEqual(row["mean_jct_gain_pct"], 100*1050/2250)
        self.assertEqual(row["seed_mean_jct_gain_pct"], 40)
        self.assertEqual(row["mean_jct_gain_pct_lo95"], 20)
        self.assertEqual(row["mean_jct_gain_pct_hi95"], 60)
        self.assertEqual(row["p95_jct_gain_pct"], 60)
        self.assertEqual(row["submission_pp"], 0)
        self.assertEqual(row["submission_pp_lo95"], 0)
        self.assertAlmostEqual(row["drain_pp"], row["mean_jct_gain_pct"])
        self.assertEqual(row["drain_pp_hi95"], row["mean_jct_gain_pct_hi95"])
        self.assertIsNone(row["mean_queue_gain_pct"])
        self.assertEqual(row["mean_queue_reduction_s_lo95"], 0)
        self.assertEqual(table["new", "native"]["mean_jct_gain_pct"], 20)
        self.assertFalse(table["new", "native"]["exceeds_25pct"])

    def test_occupancy_is_time_weighted(self):
        short = analysis.account(*fixture("share", 1, (300, 300), submitted=1), 4)
        long = analysis.account(*fixture("share", 2, (300, 600), submitted=3), 4)
        result = analysis.phases(short+long)
        self.assertEqual(result["submission_rounds"], 4)
        self.assertEqual(result["submission_mean_inflight"], 5/4)
        self.assertEqual(result["submission_assigned_pct"], 100*8/16)
        self.assertEqual(result["submission_mean_jct_s"], 5*300/4)

    def test_reject_inconsistent_history_or_pairing(self):
        run, rows = fixture("share", 1)
        rows[0]["pending"].append("job_0")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analysis.account(run, rows, 4)
        groups = windows()
        groups[1]["new"].jobs["job_0"]["input_iter"] += 1
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            analysis.validate(groups, PLAN)
        del groups[1]
        with self.assertRaisesRegex(ValueError, "Missing"):
            analysis.validate(groups, PLAN)

    def test_dev_selection_and_audited_files_with_separate_archive(self):
        matrix = analysis.matrix
        plan = dict(PLAN, stage="dev", seeds=list(range(3901, 3905)), policies=["share", "native", *matrix.ARMS],
                    primary=dict(**LABELS, policy="short", control="share"))
        cells = matrix.cells(plan)
        with TemporaryDirectory() as tmp, patch.object(matrix.previous, "BASE", Path(tmp)/"archive"):
            base = Path(tmp)/"dev"
            write_json(base/"freeze.json", plan)
            write_json(matrix.previous.BASE/"freeze.json", {"older": True})
            write_json(matrix.previous.BASE/"holdout"/"freeze.json", {"share": True})
            files = {}
            for c in cells:
                path = matrix.folder(base, c)
                run, rows = fixture(c.policy, c.seed)
                run.manifest["freeze_sha256"] = digest(path.parent.parent/"freeze.json")
                write_json(path/"run.json", run.manifest)
                write_json(path/"jobs.json", list(run.jobs.values()))
                write_json(path/"metrics.json", run.metrics)
                with gzip.open(path/"rounds.jsonl.gz", "wt", encoding="utf8") as stream:
                    for row in rows:
                        print(json.dumps(row), file=stream)
                files[path.name] = {k: digest(path/k) for k in analysis.prior.FILES}
            write_json(base/"audit.json", dict(complete_matrix=True, freeze_sha256=digest(base/"freeze.json"),
                                               files=files))
            meta = analysis.analyze(base)
            self.assertEqual(meta["primary"]["policy"], "short")
            self.assertEqual(meta["output_sha256"]["summary.csv"], digest(base/"summary.csv"))
            selected = matrix.selection(base)
            self.assertEqual(selected["winner"], "marginal")
            self.assertEqual(set(selected["means"]), set(matrix.ARMS))
            write_json(matrix.folder(base, cells[0])/"jobs.json", [])
            with self.assertRaisesRegex(ValueError, "after audit"):
                analysis.analyze(base)


if __name__ == "__main__":
    unittest.main()
