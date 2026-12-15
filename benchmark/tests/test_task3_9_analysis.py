"""Job-level fairness, cost accounting and paired-window inference for Task 3.9."""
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
import task3_9_analysis as analysis


LABELS = dict(mix=90, load=3, cpu=6)
COMPARISONS = (("native", "share"),)


def fixture(seed, policy, times, wait=0):
    data = ((1, "moe", "cpu_sensitive"), (1, "bert", "cpu_cache_sensitive"),
            (2, "bert", "low_sensitivity"), (4, "wide_resnet", "low_sensitivity"))
    jobs = {}
    for i, (cards, family, template) in enumerate(data):
        uid = f"job_{i}"
        jobs[uid] = dict(job=uid, arrive_round=0, batch=64, model_key=family, family=family,
                         requested_gpus=cards, input_iter=100, k_samples_per_s=10, reference_seconds=150*(i+1),
                         reference_device_key="1_a100", reference_source="requested_official_exact",
                         template=template, remaining_iterations=0, changes=0, jct_s=times[i], queue_s=wait,
                         start_time_s=wait, completion_time_s=times[i])
    manifest = dict(**LABELS, seed=seed, policy=policy, rounds=1, origin=0,
                    trace_sha256="t", topology_sha256="g", labels_sha256="l")
    rows, gpu, charge = [], 0, 0
    for t in range(0, max(times), 300):
        running = []
        for uid, job in jobs.items():
            if wait <= t < job["jct_s"]:
                extra = policy == "native" and uid == "job_3" and t > wait
                changed = t == wait or extra and t == wait+300
                cards = job["requested_gpus"] * (2 if extra else 1)
                gpu += cards
                job["changes"] += changed
                charge += min(10*cards, 40) * changed
                running.append(dict(job=uid, nodes=[["node", cards]], gpu="a100", changed=changed,
                                    effective_samples_per_s=99, gpu_samples_per_s=100))
        rows.append(dict(round=t//300, running=running))
    metrics = dict(rounds=len(rows), stop_reason="drained", submitted=4, completed=4,
                   gpu_rounds_by_lookup={"exact": gpu}, charge_s=charge)
    return Run(f"run_{seed}_{policy}", manifest, metrics, jobs, 0), rows


def window(seed, new, ref, wait=0):
    result = {}
    for policy, times, queued in (("native", new, wait), ("share", ref, 0)):
        run, rows = fixture(seed, policy, times, queued)
        analysis.account(run, rows, 16)
        result[policy] = run
    return result


class Analysis39(unittest.TestCase):
    def test_thresholds_are_strict_and_use_paired_jobs(self):
        group = window(3901, [3300, 4500, 6000, 6300], [3000]*4)
        result = analysis.analyze_group(LABELS, {3901: group}, COMPARISONS)
        by_scope = {r["scope"]: r for r in result["summary"]}
        row = by_scope["all"]
        for threshold, count in ((10, 3), (50, 2), (100, 1)):
            self.assertEqual(row[f"slower_over_{threshold}pct"], count)
            self.assertEqual(row[f"share_slower_over_{threshold}pct"], 25*count)
        self.assertEqual(row["max_jct_ratio"], 2.1)
        self.assertEqual(row["worst_job"], "job_3")
        self.assertEqual(row["worst_seed"], 3901)
        self.assertEqual(row["p95_slowdown"], 15)
        self.assertEqual(by_scope["moe"]["slower_over_10pct"], 0)
        self.assertEqual(by_scope["4"]["slower_over_100pct"], 1)
        self.assertEqual(by_scope["low_sensitivity"]["slower_over_50pct"], 2)
        self.assertIsNone(row["mean_queue_gain_pct"])
        self.assertIsNone(row["share_slower_over_10pct_lo95"])

    def test_initial_start_and_later_charge_are_separate(self):
        group = window(3901, [1200]*4, [1500]*4, wait=300)
        data = analysis.analyze_group(LABELS, {3901: group}, COMPARISONS)
        row, = [r for r in data["pairs"] if r["scope"] == "all"]
        self.assertEqual(row["changes"], 5)
        self.assertEqual(row["mean_reconfigs"], .25)
        self.assertEqual(row["startup_charge_s"], 80)
        self.assertEqual(row["charge_s"], 120)
        self.assertEqual(row["mean_reconfig_charge_s"], 10)
        self.assertEqual(row["control_reconfig_charge_s"], 0)
        self.assertEqual(row["total_queue_s"], 1200)
        self.assertEqual(row["gpu_hours"], 32/12)
        self.assertFalse(row["meets_target"])

    def test_pooled_not_average_of_window_ratios(self):
        groups = {s: window(s, [1800]*4, [1200 if s%2 else 4800]*4) for s in range(3901, 3909)}
        data = analysis.analyze_group(LABELS, groups, COMPARISONS)
        self.assertEqual(len(data["pairs"]), 8*len(analysis.prior.SCOPES))
        row, = [r for r in data["summary"] if r["scope"] == "all"]
        self.assertEqual(row["mean_jct_gain_pct"], 40)
        self.assertEqual(row["mean_jct_wins"], 4)
        self.assertEqual(row["p95_jct_gain_pct"], 62.5)
        self.assertEqual(row["share_slower_over_10pct"], 50)
        self.assertLess(row["share_slower_over_10pct_lo95"], 50)
        self.assertGreater(row["share_slower_over_10pct_hi95"], 50)
        self.assertEqual(row["share_slower_over_50pct_hi95"], 0)
        self.assertEqual(row["mean_reconfig_charge_reduction_s_hi95"], -10)

    def test_broken_charges_fail(self):
        run, rows = fixture(3901, "native", [1200]*4)
        run.metrics["charge_s"] += 1
        with self.assertRaisesRegex(ValueError, "charge total"):
            analysis.account(run, rows, 16)
        rows[0]["running"][0]["changed"] = False
        with self.assertRaisesRegex(ValueError, "initial placement"):
            analysis.account(run, rows, 16)

    def test_window_or_template_drift_fails(self):
        group = window(3901, [1200]*4, [1500]*4)
        with patch.multiple(analysis.matrix, SEEDS=(3901,), POLICIES=("share", "native")):
            analysis.check_group(LABELS, {3901: group}, (3901,))
            group["native"].jobs["job_0"]["template"] = "low_sensitivity"
            with self.assertRaisesRegex(ValueError, "paired job"):
                analysis.check_group(LABELS, {3901: group}, (3901,))
            with self.assertRaisesRegex(ValueError, "Missing or extra"):
                analysis.check_group(LABELS, {}, (3901,))

    def test_complete_audited_analysis_and_stale_files(self):
        for seed, sample in ((3801, "recheck"), (3901, "holdout")):
            with self.subTest(sample=sample):
                self.verify_audited_files(seed, sample)

    def verify_audited_files(self, seed, sample):
        m = analysis.matrix
        cells = tuple(m.Cell(90, 3, 6, seed, p) for p in m.POLICIES)
        with TemporaryDirectory() as tmp, patch.multiple(m, MIXES=(90,), SEEDS=(3901,)), \
                patch.multiple(analysis, JOBS=4, CAPACITY=16, RECHECK_SEEDS=(3801,)):
            base = Path(tmp)
            write_json(base/"holdout"/"freeze.json", dict(control=True))
            write_json(base/"freeze.json", dict(primary=analysis.PRIMARY, seeds=[seed], cells=len(cells),
                       mixes=list(m.MIXES), policies=list(m.POLICIES),
                       controls_sha256=digest(base/"holdout"/"freeze.json")))
            files = {}
            for c in cells:
                path = m.folder(base, c)
                run, rows = fixture(seed, c.policy, [1200 if c.policy == "native" else 1500]*4)
                run.manifest["freeze_sha256"] = digest(path.parent.parent/"freeze.json")
                write_json(path/"run.json", run.manifest)
                write_json(path/"metrics.json", run.metrics)
                write_json(path/"jobs.json", list(run.jobs.values()))
                with gzip.open(path/"rounds.jsonl.gz", "wt", encoding="utf8") as stream:
                    for r in rows:
                        print(json.dumps(r), file=stream)
                files[path.name] = {k: digest(path/k) for k in analysis.prior.FILES}
            write_json(base/"audit.json", dict(complete_matrix=True, freeze_sha256=digest(base/"freeze.json"),
                                               files=files))
            result = analysis.analyze(base)
            self.assertEqual(result["sample"], sample)
            self.assertEqual(result["runs"], 4)
            self.assertEqual(result["primary"]["mean_jct_gain_pct"], 20)
            self.assertFalse(result["primary"]["meets_target"])
            self.assertEqual(result["output_sha256"]["summary.csv"], digest(base/"summary.csv"))
            write_json(m.folder(base, cells[0])/"jobs.json", [])
            with self.assertRaisesRegex(ValueError, "after audit"):
                analysis.load_runs(base)


if __name__ == "__main__":
    unittest.main()
