"""Frozen Task 4.3 generation, clocks and independent reconstruction. No replay required."""
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
import task4_3_holdout as h


class SyntheticHoldout(unittest.TestCase):
    def test_linear_interpolation_and_upper_half_tie(self):
        population = [600, 601, 601, 1573360]
        self.assertEqual(h.interpolate(population, 0), 600)
        self.assertEqual(h.interpolate([600,601], h.SCALE//2), 601)
        self.assertEqual(h.interpolate(population, h.SCALE//2), 601)
        self.assertEqual(h.interpolate(population, h.SCALE-1), 1573360)
        with self.assertRaisesRegex(ValueError,"quantile"):
            h.interpolate(population,h.SCALE)

    def test_inclusive_continuous_and_bursty_clocks(self):
        for rounds in (12,19,58,120):
            def bins(n):
                ts = [h.clock(i,n,rounds) for i in range(n)]
                self.assertEqual((ts[0],ts[-1]), (0,rounds*300))
                return Counter(max(0,(t-1)//300) for t in ts)
            stream = bins(320)
            self.assertEqual(set(stream),set(range(rounds)))
            self.assertLessEqual(max(stream.values())-min(stream.values()),1)
            self.assertEqual(sorted(bins(160).values()),[40]*4)

    def test_frozen_sources_and_independent_reconstruction(self):
        all_ids = set()
        with TemporaryDirectory() as tmp:
            for stage, seeds, size in (("main",h.SEEDS,320),("short",h.SHORT_SEEDS,160)):
                base = Path(tmp)/stage/"holdout"
                plan = h.prepare(base,h.ARENA)
                self.assertEqual(plan,h.verify(base,h.ARENA))
                self.assertEqual(plan["seeds"],list(seeds))
                self.assertEqual(plan["source_audit"]["unused_ids"],133)
                self.assertFalse(plan["source_audit"]["independent_real_trace"])
                self.assertEqual(len(plan["inputs"]),len(seeds))
                for cell in h.cells(seeds):
                    src = h.inputs(base,cell)
                    meta = plan["inputs"][src.name]
                    self.assertEqual(meta["tick_first"],300)
                    self.assertEqual(meta["tick_last"],300*(1+meta["rounds"]))
                    actual = h.audit37.primary.source_rows(src/h.TRACE)
                    self.assertGreater(min(int(row["submission_time"]) for row in actual),0)
                    k = size//160
                    self.assertEqual(meta["cards"],{"1":48*k,"2":64*k,"4":48*k})
                    self.assertEqual(meta["models"],{"moe__690M":80*k,"bert__760M":40*k,"wide_resnet__500M":40*k})
                    self.assertEqual(meta["templates"],{"cpu_sensitive":40*k,"low_sensitivity":80*k,
                                                        "cpu_cache_sensitive":40*k})
                    codes = h.read_json(src/"labels.json")
                    self.assertTrue(all_ids.isdisjoint(codes))
                    all_ids.update(codes)
                    self.assertEqual(meta["duration_seed"],430000+cell.seed)
                (src/"labels.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError,"Input drift"):
                    h.verify(base,h.ARENA)
        self.assertEqual(len(all_ids),3040)


if __name__ == "__main__":
    unittest.main()
