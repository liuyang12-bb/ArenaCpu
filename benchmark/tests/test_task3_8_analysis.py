"""Paired windows, counterfactual controls and realized card accounting for Task 3.8."""
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import digest, read_json, write_json
from task3_1_analysis import Run, SOURCES
import task3_8_analysis as analysis


POLICIES = ("share", "preview", "joint")
COMPARISONS = (("joint", "share"), ("joint", "preview"), ("preview", "share"))
LABELS = dict(mix=90, load=3, cpu=6)


def fixture(policy, seed, jct=None, wait=0):
    # The diagnostic arm saves 20% in odd windows and 40% in even windows.
    reference = 1500 if seed % 2 else 3000
    default = {"share": reference, "preview": 1200 if seed % 2 else 2400,
               "joint": 1200 if seed % 2 else 1800}
    jct = jct or [default[policy]] * 4
    meta = dict.fromkeys(SOURCES, "fixed")
    meta.update(**LABELS, capped=False, policy=policy, seed=seed, ram=62.5, percent=50, supply=1.1,
                skip_rounds=0, input_map="cards", overhead="arena", rounds=1, execution_policy="share",
                wall_seconds=2, invalid_candidates=0, swap_exceptions=0, labels_sha256="labels")
    data = [(1, "moe", "cpu_sensitive"), (1, "moe", "low_sensitivity"),
            (2, "bert", "low_sensitivity"), (4, "wide_resnet", "cpu_cache_sensitive")]
    jobs = {}
    for i, (width, family, template) in enumerate(data):
        uid = f"job_{i}"
        jobs[uid] = dict(job=uid, arrive_round=0, batch=128, model_key=family, family=family,
                         requested_gpus=width, input_iter=1000, k_samples_per_s=10, reference_seconds=500,
                         reference_device_key="1_a100", reference_source="requested_official_exact",
                         template=template, remaining_iterations=0, changes=0, jct_s=jct[i], queue_s=wait,
                         start_time_s=wait, completion_time_s=jct[i])
    rows, total = [], 0
    for t in range(max(jct)//300):
        active = []
        for uid, job in jobs.items():
            if wait <= 300*t < job["jct_s"]:
                n = job["requested_gpus"] + int(uid == "job_0" and policy == "joint")
                total += n
                active.append(dict(job=uid, nodes=[["node", n]], gpu="a100",
                                   effective_samples_per_s=99, gpu_samples_per_s=100))
        rows.append(dict(round=t, running=active))
    metrics = dict(rounds=len(rows), stop_reason="drained", submitted=4, completed=4, schedule_mean_wall_s=.01,
                   schedule_p95_wall_s=.01, schedule_total_wall_s=.01*len(rows), gpu_rounds_by_lookup={"exact": total})
    run = Run(f"run_{seed}_{policy}", meta, metrics, jobs, 0)
    metrics["placements"] = analysis.exposure(run, rows, 16)
    return run, rows


def group(seeds):
    return {s: {p: fixture(p, s)[0] for p in POLICIES} for s in seeds}


def select(table, control="share", scope="all"):
    row, = [r for r in table if r["scope"] == scope and r["policy"] == "joint" and r["control"] == control]
    return row


class Task38Analysis(unittest.TestCase):
    def test_pooled_gain_and_realized_exposure_against_each_control(self):
        data = analysis.analyze_group(LABELS, group((3701, 3702)), POLICIES, COMPARISONS)
        result = select(data["summary"])
        self.assertEqual((result["jobs"], result["target_hits"], result["mean_jct_wins"]), (8, 1, 2))
        self.assertAlmostEqual(result["mean_jct_gain_pct"], 100/3)
        self.assertEqual(result["p95_jct_gain_pct"], 40.)
        self.assertEqual(result["seed_mean_jct_gain_pct"], 30.)
        self.assertEqual(result["queue_ties"], 2)
        self.assertIsNone(result["mean_queue_gain_pct"])
        self.assertEqual(result["expanded_jobs_pct"], 25)
        self.assertEqual(result["control_expanded_jobs_pct"], 0)
        self.assertEqual(result["submission_assigned_pct"], 100*9/16)
        self.assertEqual(result["mean_assigned_cards"], 9/4)
        self.assertAlmostEqual(result["gpu_hours"], 90/12)
        self.assertAlmostEqual(result["gpu_hours_saved_pct"], 25)
        prior = select(data["summary"], "preview")
        self.assertAlmostEqual(prior["mean_jct_gain_pct"], 100/6)
        self.assertEqual(prior["mean_jct_ties"], 1)
        self.assertEqual(prior["p95_jct_gain_pct"], 25.)
        self.assertAlmostEqual(select(data["summary"], scope="moe")["contribution_pp"], 100/6)
        self.assertAlmostEqual(result["mean_queue_pp"]+result["mean_run_pp"], 100/3)

    def test_paired_confidence_intervals(self):
        data = analysis.analyze_group(LABELS, group(range(3701, 3709)), POLICIES, COMPARISONS)
        main = select(data["summary"])
        self.assertTrue(20 < main["mean_jct_gain_pct_lo95"] < main["mean_jct_gain_pct_hi95"] <= 40)
        self.assertIsNone(main["mean_queue_gain_pct_lo95"])
        self.assertEqual(main["mean_queue_reduction_s_hi95"], 0)
        self.assertTrue(main["gpu_hours_saved_pct_lo95"] <= 25 <= main["gpu_hours_saved_pct_hi95"])

    def test_mean_gain_can_hide_tail_or_queue_regression(self):
        windows = group([3702])
        windows[3702]["joint"] = fixture("joint", 3702, jct=[3600, 900, 900, 900], wait=300)[0]
        summary = analysis.analyze_group(LABELS, windows, POLICIES, COMPARISONS)["summary"]
        main = select(summary)
        self.assertTrue(main["meets_target"])
        self.assertFalse(main["target_and_no_regressions"])
        self.assertEqual(main["share_slower_over_10pct"], 25.)
        self.assertEqual(main["p95_jct_gain_pct"], -20.)
        self.assertEqual(main["mean_queue_reduction_s"], -300)
        self.assertEqual(main["queue_losses"], 1)

    def test_reject_bad_gpu_ledgers(self):
        run, rows = fixture("joint", 3701)
        with self.assertRaisesRegex(ValueError, "Incomplete placement"):
            analysis.exposure(run, rows[:-1], 16)
        with self.assertRaisesRegex(ValueError, "GPU budget"):
            analysis.exposure(run, rows, 8)
        rows[-1]["running"].pop()
        with self.assertRaisesRegex(ValueError, "Active time"):
            analysis.exposure(run, rows, 16)


    def test_ablation_counts_and_paired_inputs(self):
        groups = group((3701,))
        variant = fixture("share", 3701)[0]
        variant.manifest["policy"] = "fixed_type"
        groups[3701]["fixed_type"] = variant
        names = (*POLICIES, "fixed_type")
        with patch.object(analysis.prior, "SEEDS", (3701,)):
            analysis.check_group(LABELS, groups, names)
            rows = analysis.analyze_group(LABELS, groups, names, analysis.comparisons(names))["summary"]
            self.assertEqual(len([r for r in rows if r["scope"] == "all"]), 5)
            self.assertEqual(len([r for r in rows if r["scope"] == "bert"]), 2)
            self.assertFalse(select(rows, "fixed_type")["meets_target"])
            variant.jobs["job_0"]["template"] = "changed"
            with self.assertRaisesRegex(ValueError, "Mismatched paired job"):
                analysis.check_group(LABELS, groups, names)
            groups[3701].pop("fixed_type")
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                analysis.check_group(LABELS, groups, names)

    def test_cli_binds_legacy_and_new_files_to_the_audit(self):
        matrix = analysis.matrix
        cells = (matrix.Cell(90, 3, 6, 3701, "joint"),)
        with TemporaryDirectory() as tmp, patch.multiple(analysis.prior, SEEDS=(3701,), JOBS=4, CAPACITY=16), \
                patch.multiple(matrix, CELLS=cells, POLICIES=("joint",)):
            base, archive = Path(tmp)/"new", Path(tmp)/"archive"
            write_json(archive/"freeze.json", {"archive": True})
            write_json(archive/"audit.json", {"complete_matrix": True})
            pins = dict(archive_audit_sha256=digest(archive/"audit.json"),
                        archive_freeze_sha256=digest(archive/"freeze.json"))
            files = {}
            targets = analysis.selected(base, archive)
            for cell in sorted(targets, key=lambda c: c.policy == "joint"):
                if cell.policy == "joint":
                    primary = dict(**LABELS, policy="joint", control="share", strict_goal_pct=20)
                    write_json(base/"freeze.json", dict(primary=primary, controls=files, cells=1,
                               previous_freeze_sha256=pins["archive_freeze_sha256"],
                               previous_audit_sha256=pins["archive_audit_sha256"]))
                path = targets[cell]
                run, rows = fixture(cell.policy, cell.seed)
                run.manifest["freeze_sha256"] = digest((base if cell.policy == "joint" else archive)/"freeze.json")
                write_json(path/"run.json", run.manifest)
                run.metrics.pop("placements")
                write_json(path/"metrics.json", run.metrics)
                write_json(path/"jobs.json", list(run.jobs.values()))
                with gzip.open(path/"rounds.jsonl.gz", "wt", encoding="utf8") as stream:
                    for row in rows:
                        print(json.dumps(row), file=stream)
                files[path.name] = {f: digest(path/f) for f in analysis.FILES}
            write_json(base/"audit.json", dict(runs=1, freeze_sha256=digest(base/"freeze.json"), files=files,
                       complete_matrix=True, budget_violations=0, rate_mismatches=0, **pins))
            with patch.object(sys, "argv", ["analysis", "--base", str(base), "--archive", str(archive)]):
                analysis.main()
            report = read_json(base/"analysis.json")
            self.assertEqual((report["runs"], report["controls"]), (1, 2))
            self.assertEqual(report["primary"]["mean_jct_gain_pct"], 20.)
            self.assertFalse(report["primary"]["meets_target"])
            self.assertTrue(all((base/(k+".csv")).exists() for k in ("runs", "pairs", "summary")))
            write_json(next((archive/"runs").glob("*/jobs.json")), [])
            with self.assertRaisesRegex(ValueError, "after audit"):
                analysis.load_runs(base, archive)


if __name__ == "__main__":
    unittest.main()
