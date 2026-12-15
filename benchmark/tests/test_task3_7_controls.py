"""Validate counterfactual control semantics and exact offline pairing."""
from itertools import combinations
from pathlib import Path
from random import Random
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task3_7_matrix as m
import task3_7_run as runner
import task3_7_headroom as h


class Controls(unittest.TestCase):
    def test_paired_windows(self):
        self.assertEqual(len(set(m.CELLS)), 256)
        self.assertEqual(len({m.inputs(Path("."), c) for c in m.CELLS}), 64)
        self.assertEqual(len({m.folder(Path("."), c) for c in m.CELLS}), 256)
        for seed in m.SEEDS:
            order = m.design(seed)
            for mix in m.MIXES:
                single = [x for x in order.values() if m.cards(x[0], mix) == 1]
                self.assertEqual(len(single)*100, 160*mix)
                self.assertEqual(sum(y[2]=="cpu_sensitive" for y in single)*4, len(single))
                self.assertEqual(sum(y[1][0]=="moe__690M" for y in single)*2, len(single))

    def test_pair_fixed_work_and_template(self):
        # Clock duration is calibrated once using direct one-card reference times.
        rates = {}
        for model, batch, gpu in m.TYPES:
            table = rates.setdefault(model.replace("__", "_")+f"_{batch}", {})
            for width in (1, 2, 4):
                table[f"1_{gpu}_1_n_{width}_d"] = (batch*width, True)
        raw = [dict(job_id=str(i), duration=500+i, submission_time=i, deadline=i+75) for i in range(160)]
        templates = []
        for mix in m.MIXES:
            rows, labels, n, total, fallback = m.generate(
                raw, 3701, mix, 3, dict.fromkeys(("a100", "a10", "a40", "v100"), 4), rates)
            self.assertEqual(total, 1000*sum(x["duration"] for x in raw))
            self.assertEqual(fallback, 0)
            self.assertEqual(rows[-1]["submission_time"], 300*n)
            self.assertTrue(all(int(x["deadline"]) == x["submission_time"]+75 for x in rows))
            templates.append([(r["job_id"], r["model_name"], r["gpu_type"], r["num_iteration"],
                               labels[r["job_id"]]) for r in rows])
        self.assertEqual(templates, [templates[0]]*4)

    def test_cap_keeps_restoration_and_prior_protection(self):
        sched = SimpleNamespace(disable_scaling=False, _job_init_gpu_num_table={"x": 4})
        def search(job, fail, unused):
            if fail:
                raise ValueError()
            return sched.disable_scaling
        sched._job_upgrade_search = search
        runner.limit_growth(sched)
        job = SimpleNamespace(uuid="x", resource_quota=SimpleNamespace(gpu_num=4))
        self.assertTrue(sched._job_upgrade_search(job, False, 0))
        self.assertFalse(sched.disable_scaling)
        with self.assertRaises(ValueError):
            sched._job_upgrade_search(job, True, 0)
        self.assertFalse(sched.disable_scaling)
        job.resource_quota.gpu_num = 2
        self.assertFalse(sched._job_upgrade_search(job, False, 0))
        sched.disable_scaling = True
        self.assertTrue(sched._job_upgrade_search(job, False, 0))
        self.assertTrue(sched.disable_scaling)

    def test_fixed_labels_fail_closed(self):
        records = {"x": {}}
        with self.assertRaises(ValueError):
            runner.assign(records, {"y":"cpu_sensitive"}, 50)
        runner.assign(records, {"x":"cpu_sensitive"}, 50)
        self.assertEqual(records["x"]["template"], "cpu_sensitive")

    def test_matching_parallel_actions_and_disconnected_components(self):
        edges = [h.Edge(a, b, "i", "", x, x, 0, 2) for a, b, x in
                 (("a","b",9), ("a","c",5), ("b","d",6), ("c","a",7), ("e","f",1))]
        tallies, optimum = h.disjoint(edges)
        self.assertEqual(tallies["paid_one"], 9)
        self.assertEqual(tallies["greedy_paid"], 10)
        self.assertEqual(tallies["paid"], 14)
        self.assertEqual(len(optimum), 3)

    def test_matching_exhaustive(self):
        rng = Random(3701)
        for _ in range(40):
            edges = [h.Edge(a, b, "j", "k", rng.randrange(1, 13), rng.randrange(-2, 6), 0, 2)
                     for a, b in rng.sample(list(combinations("abcdef", 2)), 8)]
            for metric in ("free", "paid"):
                expected = max(sum(getattr(e, metric) for e in collection)
                               for count in range(4) for collection in combinations(edges, count)
                               if len({n for e in collection for n in (e.a, e.b)}) == 2*count)
                found = h.exact_matching(edges, metric)
                self.assertEqual(sum(getattr(e, metric) for e in found), expected)


if __name__ == "__main__":
    unittest.main()
