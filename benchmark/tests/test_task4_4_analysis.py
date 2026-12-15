from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import task4_4_matrix as m
from task4_4_analysis import comparisons, edges, shapley
from task4_4_cross import restricted


class Factorial(unittest.TestCase):
    def test_unique_flags(self):
        self.assertEqual(len(set(m.flags(p) for p in m.A)),8)
        self.assertEqual(m.flags("resource"),(True,False,False))
        self.assertEqual(m.flags("order_only"),(False,False,True))
        self.assertEqual(m.flags("both"),(False,True,True))
        self.assertTrue(all(all(m.flags(p)) for p in m.B))
        with self.assertRaises(ValueError):
            m.flags("absent")

    def test_all_edges(self):
        self.assertEqual(len(set(edges())),12)
        for p,q in edges():
            self.assertIn((p,q),comparisons())
            self.assertEqual(sum(a!=b for a,b in zip(m.flags(p),m.flags(q))),1)
        self.assertEqual(len(comparisons()),len(set(comparisons())))
        self.assertTrue(all(("priority",q) in comparisons() for q in m.B))

    def test_interactions_split_symmetrically(self):
        # A 12s resource benefit and 6s conditional on both kinds of sorting.
        values={p:100-12*r-6*a*w for p in m.A for r,a,w in [m.flags(p)]}
        parts=shapley(values)
        for k,v in dict(resource=12,arrival=3,restart=3).items():
            self.assertAlmostEqual(parts[k],v)
        values.pop("order_only")
        with self.assertRaises(ValueError):
            shapley(values)

    def test_native_htc_restored(self):
        obj=Obj(s=Obj(disable_htc=False),p=Obj(stats=Counter()),candidate=None)
        def original(matching):
            self.assertTrue(matching.s.disable_htc)
            matching.candidate=(1,2,"grow")
        restricted(original)(obj)
        self.assertFalse(obj.s.disable_htc)
        def invalid(matching):
            matching.candidate=(1,2,"swap")
        with self.assertRaises(ValueError):
            restricted(invalid)(obj)
        self.assertFalse(obj.s.disable_htc)
