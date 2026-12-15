"""End-to-end checks on paired small-job replays, including the no-growth control."""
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
import task3_7_analysis as analysis
import task3_7_matrix as matrix


SEEDS = (3701, 3702)
CELLS = tuple(matrix.Cell(50, 3, 6, capped, seed, p)
              for seed in SEEDS for capped in (False, True) for p in ("share", "preview"))


def fake(cell):
    changed = cell.policy == "preview" and not cell.capped
    first = cell.seed == SEEDS[0]
    jct = (1200 if changed else 1500) if first else (1800 if changed else 3000)
    wait = (300 if changed else 600) if first else 0
    meta = dict.fromkeys(SOURCES, "fixed")
    meta.update(**cell._asdict(), ram=62.5, percent=50, supply=1.1, skip_rounds=0, input_map="cards",
                overhead="arena", rounds=1, execution_policy="share", wall_seconds=2, invalid_candidates=0,
                swap_exceptions=0, trace_sha256=str(cell.seed), labels_sha256="tags")
    jobs, cards = {}, {}
    for i, width in enumerate((1, 1, 2, 4)):
        name = f"job_{i}"
        jobs[name] = dict(job=name, arrive_round=0, batch=128, model_key="bert", family="bert",
                          requested_gpus=width, input_iter=1000, k_samples_per_s=10, reference_seconds=500,
                          reference_device_key="1_a100", reference_source="requested_official_exact",
                          template="cpu_sensitive", remaining_iterations=0, changes=0,
                          jct_s=jct, queue_s=wait, start_time_s=wait, completion_time_s=jct)
        cards[name] = 2 if changed and i == 0 else width
    rows = []
    for t in range(jct // 300):
        active = [dict(job=name, nodes=[["n", n]], gpu="a100", effective_samples_per_s=10,
                       gpu_samples_per_s=12) for name, n in cards.items()] if t*300 >= wait else []
        rows.append(dict(round=t, running=active))
    stats = dict(rounds=len(rows), stop_reason="drained", submitted=4, completed=4, schedule_mean_wall_s=.01,
                 schedule_p95_wall_s=.01, schedule_total_wall_s=.01*len(rows),
                 gpu_rounds_by_lookup={"exact": sum(cards.values())*((jct-wait)//300)})
    run = Run("synthetic", meta, stats, jobs, 0)
    stats["placements"] = analysis.placement_counts(run, rows, 16, cell.capped)
    return run, rows


def populate(base):
    plan = dict(cells=len(CELLS), capacity=16, inputs={},
                primary=dict(mix=50, load=3, cpu=6, capped=False, policy="preview", control="share", strict_goal_pct=20))
    for cell in CELLS:
        folder = matrix.inputs(base, cell)
        meta = dict(seed=cell.seed, mix=50, load=3, rounds=1, jobs=4, trace_sha256=str(cell.seed),
                    topology_sha256="fixed", labels_sha256="tags")
        plan["inputs"][folder.name] = meta
        write_json(folder/"meta.json", meta)
    write_json(base/"freeze.json", plan)
    freeze = digest(base/"freeze.json")
    audit = dict(complete_matrix=True, freeze_sha256=freeze, budget_violations=0, rate_mismatches=0,
                 capped_violations=0, runs=[])
    for cell in CELLS:
        path = matrix.folder(base, cell)
        run, rows = fake(cell)
        counts = run.metrics.pop("placements")["all"]
        run.manifest.update(task37_sha256="v", matrix37_sha256="v", freeze_sha256=freeze)
        write_json(path/"run.json", run.manifest)
        write_json(path/"metrics.json", run.metrics)
        write_json(path/"jobs.json", list(run.jobs.values()))
        write_json(path/"policy.json", {})
        write_json(path/"schedule.json", dict(durations_s=[.01]*len(rows)))
        with gzip.open(path/"rounds.jsonl.gz", "wt", encoding="utf8") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        audit["runs"].append(dict(run=path.name, artifact_sha256={p.name: digest(p) for p in path.iterdir()},
                                  scopes={"all": {"gpu_rounds": counts["gpu_rounds"]}},
                                  expanded_jobs=counts["expanded_jobs"], expanded_job_rounds=counts["expanded"],
                                  expanded_gpu_rounds=counts["extra_cards"]))
    write_json(base/"audit.json", audit)


class Task37Analysis(unittest.TestCase):
    def test_strict_threshold_and_synchronous_growth_contrasts(self):
        runs = {cell: fake(cell)[0] for cell in CELLS}
        with patch.multiple(matrix, CELLS=CELLS, SEEDS=SEEDS, JOBS=4):
            tables = analysis.analyze(runs)
        main, = [r for r in tables["summary"] if r["scope"] == "all" and not r["capped"]]
        self.assertEqual(main["target_hits"], 1)
        self.assertEqual(main["mean_jct_wins"], 2)
        self.assertEqual(main["seed_mean_jct_gain_pct"], 30.)
        self.assertAlmostEqual(main["mean_jct_gain_pct"], 100/3)
        self.assertEqual(main["p95_jct_gain_pct"], 40.)
        self.assertEqual(main["mean_queue_reduction_s"], 150)
        self.assertEqual(main["expanded_jobs_pct"], 25.)
        self.assertEqual(main["control_expanded_jobs_pct"], 0.)
        self.assertAlmostEqual(main["gpu_hours"], 9*9/12)
        self.assertAlmostEqual(main["mean_assigned_cards"], 9/4)
        self.assertAlmostEqual(main["extra_gpu_hours"], 9/12)
        self.assertEqual(main["submission_assigned_pct"], 100*9/32)
        self.assertEqual(main["submission_full_pct"], 0)
        rows = [r for r in tables["widths"] if not r["capped"] and r["policy"] == "preview"]
        self.assertEqual(sum(r["baseline_weight_pct"] for r in rows), 100)
        self.assertAlmostEqual(sum(r["contribution_pp"] for r in rows), 100/3)
        contrast, = [r for r in tables["scaling"] if r["scope"] == "all"]
        self.assertAlmostEqual(contrast["mean_jct_gap_pp"], 100/3)
        self.assertEqual(contrast["mean_jct_savings_gap_s"], 750.)
        self.assertEqual(contrast["preview_mean_jct_saving_s"], 750.)
        self.assertEqual(contrast["share_mean_jct_saving_s"], 0.)
        self.assertIsNone(contrast["mean_jct_gap_pp_lo95"])

    def test_bootstrap_pairs_identical_modes_and_zero_control_queue(self):
        control = analysis.pooled([([i*2+2], [0]) for i in range(8)])
        trial = analysis.pooled([([i+2], [0]) for i in range(8)])
        samples = dict(share=control, preview=trial)
        result = analysis.interaction(samples, samples)
        self.assertEqual(result["mean_jct_gap_pp_lo95"], 0.)
        self.assertEqual(result["p95_jct_gap_pp_hi95"], 0.)
        self.assertIsNone(result["mean_queue_gap_pp"])
        self.assertIsNone(result["mean_queue_gap_pp_lo95"])
        self.assertEqual(result["mean_queue_savings_gap_s_hi95"], 0.)

    def test_reject_incomplete_or_over_cap_history_including_drain(self):
        run, rows = fake(CELLS[1])
        with self.assertRaisesRegex(ValueError, "over-cap"):
            analysis.placement_counts(run, rows, 16, True)
        with self.assertRaisesRegex(ValueError, "Incomplete round"):
            analysis.placement_counts(run, rows[:-1], 16, False)
        with self.assertRaisesRegex(ValueError, "budget"):
            analysis.placement_counts(run, rows, 8, False)

    def test_cross_mode_workload_consistency(self):
        runs = {cell: fake(cell)[0] for cell in CELLS}
        with patch.multiple(matrix, CELLS=CELLS, SEEDS=SEEDS, JOBS=4):
            runs[CELLS[2]].jobs["job_0"]["template"] = "changed"
            with self.assertRaisesRegex(ValueError, "different inputs"):
                analysis.validate(runs)
            del runs[CELLS[1]]
            with self.assertRaisesRegex(ValueError, "Missing"):
                analysis.validate(runs)

    def test_cross_load_mix_and_budget_consistency(self):
        groups = [(50, 3, 6), (50, 6, 6), (50, 3, 3), (25, 3, 6)]
        selection = [matrix.Cell(*g, False, 3701, policy) for g in groups for policy in ("share", "preview")]
        runs = {c: fake(c)[0] for c in selection}
        for c in selection[-2:]:
            runs[c].jobs["job_1"]["requested_gpus"] = 2
        with patch.multiple(matrix, CELLS=selection, SEEDS=(3701,), JOBS=4):
            self.assertEqual(len(analysis.validate(runs)), 4)
            runs[selection[-2]].jobs["job_1"]["input_iter"] += 1
            with self.assertRaisesRegex(ValueError, "across mixes"):
                analysis.validate(runs)
            runs[selection[2]].jobs["job_1"]["k_samples_per_s"] += 1
            with self.assertRaisesRegex(ValueError, "across loads"):
                analysis.validate(runs)

    def test_cli_audit_hashes_and_tables(self):
        with TemporaryDirectory() as tmp, patch.multiple(matrix, CELLS=CELLS, SEEDS=SEEDS, JOBS=4, CAPACITY=16), \
                patch.object(analysis, "code", return_value="v"), patch.object(sys, "argv", ["tool", "--base", tmp]):
            base = Path(tmp)
            populate(base)
            analysis.main()
            self.assertEqual(read_json(base/"analysis.json")["primary"]["jobs"], 8)
            for key in ("runs", "pairs", "widths", "summary", "scaling"):
                self.assertTrue((base/f"{key}.csv").is_file())
            write_json(matrix.folder(base, CELLS[0])/"jobs.json", [])
            with self.assertRaisesRegex(ValueError, "after audit"):
                analysis.load_runs(base)


if __name__ == "__main__":
    unittest.main()
