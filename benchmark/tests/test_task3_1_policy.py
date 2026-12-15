"""Small synthetic placements. Pass --check-archive for the Task 3.0 cross-check."""
import copy
from collections import Counter
import gzip
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task2_9_simulate import HostModel
from task3_0_fast import IndexedCRS
from task3_1_policy import arrival_winner, install, Rerank


def table(left="a-", right="b-", extra="--"):
    result = {}
    for node, owners in enumerate((left, right, extra)):
        result[node] = {
            k: dict(type="fast" if node else "slow", used_job_id=j if j != "-" else "",
                    status="USED" if j != "-" else "IDLE") for k, j in enumerate(owners)}
    return IndexedCRS(result)


def fixture():
    catalog = dict(cpu_per_gpu=[1, 2], ram_gb_per_gpu=[1],
                   templates={"sensitive": dict(fractions=[[.25], [1.]])})
    host = HostModel(catalog, "share", 1, 1, "cards")
    pool = {n: NS(gpu_type="fast" if n else "slow") for n in range(3)}
    ri = NS(get_crs_table=table, node_pool=pool)
    jobs = [NS(uuid=j, alias="job_" + j, model_name="dummy") for j in "abc"]
    scheduler = NS(resource_interface=ri, running_job_queue=jobs[:2], pending_job_queue=[],
                   submit_init_job_queue=jobs[2:], verbose=False)
    records = {j: dict(batch=1, model_key="dummy_1", template="sensitive", k_samples_per_s=3.,
                       requested_gpus=1, remaining_iterations=1000., input_iter=1000,
                       reference_seconds=1000., debt_s=0) for j in "abc"}
    return NS(scheduler=scheduler, host=host, interval=300, round=20, records=records,
              exact=set(), gpu_time=lambda model, b, gpu, layout: 1/3 if gpu == "fast" else 1.,
              tune=lambda cards: min(10 * cards, 40),
              capacity={n: (2, f"node_{n}") for n in range(3)})


class PredictionTests(unittest.TestCase):
    def controller(self, policy):
        control = Rerank(fixture(), policy, StringIO())
        control.before_round()
        return control

    def test_shared_host_internalizes_destination_neighbour(self):
        control = self.controller("host_aware")
        original, moved = table(), table("--", "ba")
        frozen = copy.deepcopy(dict(moved))
        records = copy.deepcopy(control.engine.records)
        score, delta = control.evaluate("a", original, moved, {})
        self.assertEqual(delta, {"a": .75 * 290 - 300, "b": .75 * 300 - 900})
        self.assertEqual(score, -757.5)
        self.assertTrue(control.host.lookups)
        self.assertFalse(control.engine.host.lookups)
        self.assertEqual(records, control.engine.records)
        self.assertEqual(frozen, moved)
        self.assertEqual(original, table())

    def test_gpu_normalization_ignores_host_curve_and_caps_remaining_work(self):
        control = self.controller("gpu_norm")
        moved = table("--", "ba")
        score, delta = control.evaluate("a", table(), moved, {})
        self.assertEqual(score, 570.)
        self.assertEqual(delta["b"], 0.)
        self.assertFalse(control.host.lookups)
        control.engine.records["a"]["remaining_iterations"] = 250.
        self.assertEqual(control.evaluate("a", table(), moved, {})[0], 0.)

    def test_physical_slots_and_charging_against_start_of_round(self):
        control = self.controller("host_aware")
        self.assertEqual(control.progress("a", table()), 300.)
        self.assertEqual(control.progress("a", table("-a")), 290.)
        # Revert a temporary movement within one scheduling event.
        self.assertEqual(control.evaluate("a", table("-a"), table(), {})[0], 10.)
        self.assertEqual(control.progress("a", table("--")), 0.)
        self.assertEqual(control.progress("c", table(extra="c-")), 870.)

    def test_idle_uses_the_busiest_target_node(self):
        control = self.controller("idle")
        self.assertEqual(control.evaluate("a", table(), table("--", "ba", "a-"), {})[0], 0.)
        self.assertEqual(control.evaluate("a", table(), table("--", "b-", "a-"), {})[0], .5)
        self.assertFalse(control.host.lookups)

    def test_missing_gpu_rate_is_never_imputed(self):
        control = self.controller("host_aware")
        control.engine.gpu_time = lambda *args: 1e9
        self.assertIsNone(control.evaluate("a", table(), table("--", "ba"), {}))
        self.assertEqual(control.stats()["unrated_candidates"], 1)

    def test_arrival_peer_guard_compares_both_sets_of_neighbours(self):
        incumbent = (7., {"a": 5., "b": 2.})
        candidate = (10., {"a": 10.})  # b loses a benefit of the incumbent
        candidate2 = (9., {"a": 8., "b": 2., "c": -1.})
        candidate3 = (8., {"a": 6., "b": 2.})
        self.assertEqual(arrival_winner([incumbent, candidate, candidate2], 0, "a"), 0)
        self.assertEqual(arrival_winner([incumbent, candidate, candidate2, candidate3], 0, "a"), 3)
        self.assertEqual(arrival_winner([None, candidate3], 0, "a"), 0)
        self.assertEqual(arrival_winner([incumbent, incumbent], 1, "a"), 1)


class HookTests(unittest.TestCase):
    def test_new_arrival_changes_plan_with_budget_and_skips_restarts(self):
        engine = fixture()
        s = engine.scheduler
        job, = s.submit_init_job_queue
        s._print_modification = lambda *args: None

        def fit(crs_table, job, *args):
            plans = [NS(crs_table=table("ac"), global_mgrt_num=9),
                     NS(crs_table=table(extra="c-"), global_mgrt_num=7)]
            s._print_modification(0, plans, crs_table)
            return True, plans[0].crs_table, plans[0].global_mgrt_num

        s._fit_one_job = fit
        stream = StringIO()
        controller = install(engine, "host_arrival", stream)
        controller.before_round()
        self.assertEqual(s._fit_one_job(table(), job), (True, table(extra="c-"), 7))
        self.assertEqual(json.loads(stream.getvalue())["selected"], 1)
        s.pending_job_queue.append(job)
        self.assertEqual(s._fit_one_job(table(), job), (True, table("ac"), 9))
        self.assertEqual(controller.stats()["arrival_attempts"], 1)

    def test_upgrade_preserves_candidate_and_budget_or_stops(self):
        for stop in (False, True):
            engine = fixture()
            s = engine.scheduler
            applied = []
            candidates = {"a": (True, table("--", "ba"), 100., 7),
                          "b": (True, table("a-", "--", "bb"), 50., 6)}
            # The two-card move helps when the GPU rate scales and the host
            # can supply that increased rate.
            engine.records["b"]["k_samples_per_s"] = 1. if stop else 30.
            if not stop:
                engine.gpu_time = lambda model, batch, gpu, layout: 1. / layout[0]
            s._is_alloc_feasible = lambda *args: True
            s._get_job_rt_stat = lambda *args, **kwargs: ("fast", 1, [1], [])
            s._job_upgrade_search = lambda job, *args: candidates[job.uuid]
            s.resource_interface.apply_sched = applied.append

            def trial():
                best = None
                for job in s.running_job_queue:
                    option = s._job_upgrade_search(job, 10, 2)
                    if option[0] and (best is None or option[2] > best[2]):
                        best = option
                if best is not None:
                    s.resource_interface.apply_sched(best[1])
                    return best[3]

            s._running_jobs_upgrade_trial = trial
            output = StringIO()
            controller = install(engine, "host_upgrade", output)
            controller.before_round()
            self.assertEqual(s._running_jobs_upgrade_trial(), None if stop else 6)
            self.assertEqual(applied, [] if stop else [candidates["b"][1]])
            event = json.loads(output.getvalue())
            self.assertEqual(event["arena"], 0)
            self.assertEqual(event["selected"], None if stop else 1)
            self.assertEqual(event["nodes"], [] if stop else [["node_2", 2]])
            self.assertEqual(controller.stats()["upgrade_stopped"], int(stop))


def check_archive():
    """Compare online scores to previously recorded offline counterfactuals.

    This is a separate validation process and never installs a scheduler hook.
    """
    from task3_0_candidates import Rates
    from task3_0_slots import endpoint

    run = Path(__file__).resolve().parents[2] / "results/task3_0/runs/c6_s2901"
    archive = Rates(run)
    host = HostModel(archive.catalog, "share", 6, 62.5, "cards")
    for record in archive.jobs.values():
        record["debt_s"] = 0
    pool = {n: NS(gpu_type=gpu) for n, (gpu, _) in archive.nodes.items()}

    def empty():
        return {n: [""] * c for n, (_, c) in archive.nodes.items()}

    def restore(rows):
        return IndexedCRS({n: {g: dict(type=pool[n].gpu_type, status="USED" if j else "IDLE",
                                      used_job_id=j) for g, j in enumerate(slots)}
                           for n, slots in rows.items()})

    def gpu_time(key, batch, gpu, layout):
        device = f"{len(layout)}_{gpu}_{len(layout)}_n_{layout[0]}_d"
        return batch / archive.gpu[key][device][0]

    sched = NS(resource_interface=NS(node_pool=pool), verbose=False)
    engine = NS(host=host, scheduler=sched, records=archive.jobs, interval=300,
                tune=lambda k: min(40, 10 * k), gpu_time=gpu_time,
                capacity={n: (c, n) for n, (_, c) in archive.nodes.items()}, exact=set())
    policy = Rerank(engine, "host_aware", None)
    policy.model = {j: r["model_key"] for j, r in archive.jobs.items()}
    previous, tests, errors = {}, Counter(), Counter()

    def validate(step, scores):
        baseline = empty()
        for job, slots in previous.items():
            for n, g in slots:
                baseline[n][g] = job
        policy.previous = restore(baseline)
        state = restore({**empty(), **step["base"]})
        for option in scores["feasible"]:
            trial = state.fork()
            for n, slots in step["candidates"][option["i"]]["rows"].items():
                for g, job in enumerate(slots):
                    trial[n][g]["used_job_id"] = job
                    trial[n][g]["status"] = "USED" if job else "IDLE"
            expected = {"host_aware": option["net"][3], "gpu_norm": option["net"][0],
                        "idle": option["idle"]}
            for variant, reference in expected.items():
                policy.policy = variant
                observed = policy.evaluate(option["job"], state, trial, {})[0]
                error = abs(observed - reference)
                if not error < 1e-8:
                    raise AssertionError((step["seq"], option["i"], variant, reference, observed))
                tests[variant, step["kind"]] += 1
                errors[variant] = max(errors[variant], error)

    score_path = run.parents[1] / "analysis" / run.name / "scores.jsonl.gz"
    with gzip.open(score_path) as score_file, gzip.open(run / "decisions.jsonl.gz") as decisions, \
            gzip.open(run / "rounds.jsonl.gz") as timeline:
        scores, steps = map(json.loads, score_file), map(json.loads, decisions)
        step = next(steps)
        for row in map(json.loads, timeline):
            group = []
            for entry in row["running"]:
                archive.jobs[entry["job"]]["remaining_iterations"] = entry["remaining_iterations"]
            while step and step["round"] == row["round"]:
                group.append(step)
                if step["kind"] != "restart":
                    reference = next(scores)
                    if step["seq"] != reference["seq"]:
                        raise ValueError("Archive step mismatch")
                    if row["round"] == 0 or step["seq"] % 71 == 0:
                        validate(step, reference)
                step = next(steps, None)
            previous = endpoint(group, row, previous)
        if step is not None or next(scores, None) is not None or len(tests) != 6:
            raise ValueError("Incomplete archive")
    print(tests, errors)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-archive"]:
        check_archive()
    else:
        unittest.main()
