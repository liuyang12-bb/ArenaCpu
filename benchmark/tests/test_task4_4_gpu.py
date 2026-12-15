from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
from unittest import TestCase, skipIf
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task4_0_score import progress
from task4_4_gpu import install, nominal_layout, nominal_preview, pair_layout
try:
    import task4_0_policy as fit
    import task4_2_exchange as exchange
    from task4_2_policy import Adaptive
    from task4_2_priority import adapter
except ModuleNotFoundError as exc:
    if exc.name != "scipy":
        raise
    Adaptive = None


class NominalPreview(TestCase):
    def setUp(self):
        self.p = Obj(
            e=Obj(records={"j": {"model_key": "m"}}, tune=lambda n: min(n*10, 40)),
            ri=Obj(node_pool={i: Obj(gpu_type="a") for i in (1, 2)}),
            rates={"m": {"2_a_2_n_1_d": (9,)}}, values={"j": (8, 8000, 1, 2.5)},
            prior_slots={1: {0: "j"}, 2: {0: "x"}}, stats=Counter())
        self.t = Obj(positions={"j": [1, 2], "ignore": []}, refresh=lambda: None,
                     counts={1: {"j": 1}, 2: {"j": 1}},
                     get=lambda n: {0: {"used_job_id": "j"}})

    def test_occupancy_fee_and_nominal_cap(self):
        self.assertEqual(pair_layout(self.p, self.t), {"j": (8000, 8, 5, 20)})
        self.assertEqual(nominal_preview(self.p, self.t, set()), progress(8000, 8, 5, 20))
        self.assertEqual(self.p.stats, {"nominal_previews": 1, "nominal_layouts": 1})
        self.p.prior_slots[2][0] = "j"
        self.p.rates["m"]["2_a_2_n_1_d"] = (3,)
        self.assertEqual(nominal_layout(self.p, self.t), {"j": (8000, 8, 3, 0)})

    def test_missing_entries_conflict_and_locality(self):
        self.t.counts[2]["j"] = 2
        self.assertIsNone(pair_layout(self.p, self.t))
        self.t.counts[2]["j"] = 1
        self.p.rates["m"].clear()
        self.assertIsNone(nominal_preview(self.p, self.t, set()))
        self.assertEqual(nominal_preview(self.p, self.t, {"j"}), 0)


@skipIf(Adaptive is None, "Requires the Arena environment")
class DiagnosticSwitches(TestCase):
    def configure(self, mode):
        cls = adapter(Adaptive)
        obj = cls.__new__(cls)
        obj.arm = "balance"
        obj.stats = Counter()
        obj.s = Obj(disable_htc=False, _pending_jobs_restart_trial=lambda: None)
        obj.exchange = exchange.Matching(obj)
        obj.exchange.reset()
        with patch.object(Adaptive, "install", lambda p: None), install(mode):
            obj.install()
        self.assertEqual(obj.stats["ablate_" + mode], 1)
        return obj

    def test_no_transfer_does_not_disable_standard_htc(self):
        obj = self.configure("no_transfer")
        self.assertFalse(obj.s.disable_htc)
        obj.exchange.shortlist()
        self.assertTrue(obj.exchange.ready)
        self.assertIsNone(obj.exchange.candidate)

    def test_no_cross_preserves_same_type_pairs(self):
        obj = self.configure("no_cross")
        self.assertTrue(obj.s.disable_htc)
        jobs = [Obj(uuid=j, resource_quota=Obj(gpu_type="a", gpu_num=w, locality=[w]))
                for j, w in [("receiver", 1), ("donor", 2)]]
        obj.s.running_job_queue = jobs
        obj.s.supported_gpu_types = ("a", "b")
        obj.s._get_best_locality = lambda n, gpu: [n]
        obj.s._is_alloc_feasible = lambda *a: True
        table = Obj(totals={"a": 0, "b": 0}, by_type={"a": [1], "b": [2]}, refresh=lambda: None)
        obj.ri = Obj(get_crs_table=lambda: table)
        obj.utility = Mock(side_effect=lambda j, g, n, loc: n if j == "receiver" else .1)
        obj.exchange.shortlist()
        self.assertEqual(obj.exchange.candidate[:3], (*jobs, "grow"))
        self.assertTrue(all(c.args[1] == "a" for c in obj.utility.call_args_list))

    def test_replace_both_sites_and_restore(self):
        original = (fit.preview, exchange.layout, Adaptive.install)
        with install("no_preview"):
            self.assertIs(fit.preview, nominal_preview)
            self.assertIs(exchange.layout, pair_layout)
            with self.assertRaises(RuntimeError):
                install("no_cross")
        self.assertEqual(original, (fit.preview, exchange.layout, Adaptive.install))
        with self.assertRaises(ValueError):
            install("other")
