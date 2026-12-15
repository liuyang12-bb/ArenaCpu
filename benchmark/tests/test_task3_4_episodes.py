import csv
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_8_prepare import digest, write_json
from task2_9_profiles import CATALOG
from task2_9_simulate import HostModel
from task3_1_analysis import Run
from task3_4_episodes import analyze, follow, opportunities, settle, summarize


def fixture():
    catalog = dict(cpu_per_gpu=[6, 12], ram_gb_per_gpu=[62.5], templates={"t": {"fractions": [[.8], [1.]]}})
    host = HostModel(catalog, "share", 6, 62.5, "cards")
    job = dict(job="j", arrive_round=0, model_key="test", template="t", requested_gpus=8,
               batch=8, input_iter=6800, reference_seconds=680., k_samples_per_s=160.,
               start_time_s=500, completion_time_s=2000, jct_s=1800, queue_s=600, changes=4)
    meta = dict(cpu=6, seed=3301, policy="combined", skip_rounds=2000, rounds=4)
    run = Run("fixture", meta, {"rounds": 7}, {"j": job}, 200)
    rounds = []
    for i, (cards, rate) in enumerate(((0, 0), (4, 45), (0, 0), (4, 55), (8, 80), (4, 40), (0, 0))):
        remaining = (6800., 6800., 5337.5, 5337.5, 3550., 950., 0.)[i]
        item = dict(job="j", gpu="a100", nodes=[["node", cards, (12 if i == 3 else 6)*cards, 62.5*cards]],
                    changed=True, effective_samples_per_s=rate, gpu_samples_per_s=rate, remaining_iterations=remaining)
        rounds.append(dict(round=i, interval_start_s=200 + i * 300, running=[item] if cards else [],
                           pending=["j"] if i in (0, 2) else []))
    admissions = [dict(round=1, job="j", restart=True, requested=8, allocated=4, gpu="a100")]
    offer = dict(kind="offer", job="j", target_rate=80., after=dict(cards=4, rate=45), remaining_iterations=6800.)
    candidate = dict(kind="option", job="j", target_rate=80., before=dict(cards=4, rate=45))
    events = [dict(kind="failed", job="j", round=0, restart=False, remaining_iterations=6800.),
              dict(offer, round=0, accepted=False, restart=False, forecast={"wait_s": 300}),
              dict(offer, round=1, accepted=True, restart=True, forecast=None),
              dict(candidate, round=1, after=dict(cards=8, rate=60), selected=False, credit_s=0.,
                   remaining_iterations=6800.),
              dict(candidate, round=3, after=dict(cards=8, rate=80), selected=True, credit_s=453.75,
                   remaining_iterations=5337.5)]
    return run, host, rounds, admissions, events


def evaluate(run, host, rounds, admissions, events):
    transitions = []
    rows = follow(run, host, rounds, iter(admissions), iter(events) if events is not None else None,
                  transitions.append)
    return rows[0], summarize(rows), transitions


class Task34Episodes(unittest.TestCase):
    def test_predicted_selected_and_committed_are_distinct(self):
        r, summary, transitions = evaluate(*fixture())
        self.assertEqual((r["first_growth_option_s"], r["first_partial_speed_option_s"]), (0, 0))
        self.assertEqual((r["first_target_speed_option_s"], r["first_selected_growth_option_s"]), (600, 600))
        self.assertEqual((r["cards_recovery_s"], r["speed_recovery_s"]), (900, 900))
        self.assertEqual((r["options"], r["selected"], r["admissions"]), (2, 1, 1))
        self.assertEqual((summary["growth_jobs"], summary["growth_selected_jobs"]), (1, 1))
        self.assertEqual((r["grows"], r["shrinks"], r["pauses"], r["resumes"]), (1, 1, 1, 1))
        self.assertEqual((r["charge_s"], r["post_charge_s"]), (160, 160))
        chosen = next(t for t in transitions if t["kind"] == "option" and t["selected"])
        grown = next(t for t in transitions if "grow" in t.get("actions", []))
        self.assertLess(chosen["round"], grown["round"])
        self.assertIn("speed_recovery", grown["actions"])
        self.assertEqual((transitions[-1]["kind"], transitions[-1]["remaining_iterations"]), ("complete", 0))

    def test_veto_and_restart_followup(self):
        row, summary, transitions = evaluate(*fixture())
        self.assertEqual((row["veto_to_first_start_s"], row["veto_jct_s"]), (300, 1800))
        self.assertEqual((summary["vetoed_jobs"], summary["mean_veto_to_next_active_s"]), (1, 300))
        self.assertEqual(row["first_offer_wait_s"], 300)
        self.assertEqual(next(t["remaining_iterations"] for t in transitions if t["kind"] == "pause"),
                         6800 - 45 / 8 * 260)

    def test_committed_rates_clock_and_recovery_debt(self):
        row, summary, transitions = evaluate(*fixture())
        self.assertEqual((row["credit_checks"], summary["event_work_checks"]), (2, 5))
        self.assertTrue(all(t["interval_start_s"] == 200 + 300*t["round"] for t in transitions))
        pause = next(t for t in transitions if t["kind"] == "pause")
        self.assertEqual(pause["accounted_credit_s"], 153.75)
        resume = next(t for t in transitions if "resume" in t.get("actions", ()))
        self.assertEqual(resume["accounted_credit_s"], 453.75)
        self.assertEqual((resume["before"]["host_rate"], resume["after"]["host_rate"]), (64., 80.))
        self.assertEqual(transitions[-1]["before"]["host_rate"], 64.)
        self.assertEqual(settle(0., 80, 8, 20, 20), 2.)
        self.assertEqual(settle(2., 80, 8, 5000, 0), 0.)

    def test_unselected_credit_work_and_host_errors_rejected(self):
        for index, key, expected in ((3, "credit_s", "credit"), (4, "credit_s", "credit"),
                                     (0, "remaining_iterations", "remaining work")):
            run, host, rounds, admissions, events = fixture()
            events[index][key] += .1
            with self.assertRaisesRegex(ValueError, expected):
                evaluate(run, host, rounds, admissions, events)
        run, host, rounds, admissions, events = fixture()
        rounds[1]["running"][0]["effective_samples_per_s"] += 1
        with self.assertRaisesRegex(ValueError, "host allocation"):
            evaluate(run, host, rounds, admissions, events)

    def test_readmission_does_not_reset_credit(self):
        run, host, rounds, admissions, events = fixture()
        admissions.append(dict(admissions[0], round=3))
        events.insert(-1, dict(events[2], round=3, remaining_iterations=5337.5))
        row, _, transitions = evaluate(run, host, rounds, admissions, events)
        self.assertEqual(row["admissions"], 2)
        self.assertEqual([t["accounted_credit_s"] for t in transitions if t["kind"] == "admission"], [0., 453.75])

    def test_no_instrumentation_is_not_a_zero_opportunity_count(self):
        run, host, rounds, _, _ = fixture()
        run.manifest["policy"] = "share"
        row, summary, _ = evaluate(run, host, rounds, [], None)
        self.assertIsNone(row["options"])
        self.assertIsNone(summary["growth_jobs"])
        self.assertEqual(summary["admitted_jobs"], 0)
        self.assertIsNone(row["cards_recovery_s"])

    def test_speed_and_card_growth_can_disagree(self):
        option = dict(requested=8, target_rate=80., before=dict(cards=4, rate=40))
        self.assertEqual(opportunities(dict(option, after=dict(cards=4, rate=85))), ["speedup", "target_speed"])
        self.assertEqual(opportunities(dict(option, after=dict(cards=8, rate=35))), ["growth", "full_cards"])

    def test_missing_offer_and_incomplete_drain_are_rejected(self):
        run, host, rounds, admissions, events = fixture()
        with self.assertRaises(ValueError):
            evaluate(run, host, rounds, admissions, events[:2])
        with self.assertRaises(ValueError):
            evaluate(run, host, rounds[:-1], admissions, events)

    def test_parallel_merge_preserves_both_gzip_members(self):
        run, _, rounds, admissions, events = fixture()
        run.jobs["j"].update(remaining_iterations=0., template="low_sensitivity", k_samples_per_s=1000.)
        with TemporaryDirectory() as tmp:
            runs, out = Path(tmp) / "runs", Path(tmp) / "out"
            for p in ("combined", "share"):
                folder = runs / p
                write_json(folder / "run.json", dict(run.manifest, policy=p, catalog_sha256=digest(CATALOG),
                                                     overhead="arena", input_map="cards", ram=62.5))
                write_json(folder / "jobs.json", list(run.jobs.values()))
                write_json(folder / "metrics.json", dict(run.metrics, stop_reason="drained", submitted=1, completed=1))
                with gzip.open(folder / "rounds.jsonl.gz", "wt") as f:
                    f.write("\n".join(map(json.dumps, rounds)))
                if p == "combined":
                    with gzip.open(folder / "events.jsonl.gz", "wt") as f:
                        f.write("\n".join(map(json.dumps, events)))
                    (folder / "admissions.jsonl").write_text(json.dumps(admissions[0]), encoding="utf-8")
            summaries = analyze(runs, out, workers=2)
            self.assertEqual([x["run"] for x in summaries], ["combined", "share"])
            with (out / "episodes.csv").open(encoding="utf-8") as f:
                self.assertEqual([x["run"] for x in csv.DictReader(f)], ["combined", "share"])
            with gzip.open(out / "transitions.jsonl.gz", "rb") as stream:
                done = [x["run"] for x in map(json.loads, stream) if x["kind"] == "complete"]
                self.assertEqual(done, ["combined", "share"])


if __name__ == "__main__":
    unittest.main()
