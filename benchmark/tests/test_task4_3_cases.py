from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from task4_3_cases import components


class Replacements(TestCase):
    def test_repeated_participation_is_counted_once(self):
        old={j:dict(jct_s=900,queue_s=300,start_time_s=900) for j in "abcd"}
        new={j:dict(r,jct_s=900+delta) for (j,r),delta in zip(old.items(),(600,-300,0,300))}
        out=components(old,new,[dict(donor="a",receiver="b"),dict(donor="b",receiver="c")])
        self.assertEqual((out["both_jobs"],out["peers_jobs"]),(1,1))
        self.assertEqual(out["all_jct_s_added"],600)
        self.assertEqual(out["both_jct_s_added"],-300)
        self.assertEqual(out["peers_jct_s_added"],300)

    def test_unmatched_jobs_rejected(self):
        with self.assertRaises(ValueError):
            components({"a":{}},{"b":{}},[])
        with self.assertRaises(ValueError):
            components({"a":{}},{"a":{}},[dict(donor="a",receiver="b")])
