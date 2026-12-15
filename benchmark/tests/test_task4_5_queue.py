from collections import Counter
from pathlib import Path
from unittest import TestCase
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import task4_5_matrix as m
from task4_5_queue import scan
from task4_5_paths import cases


class QueueTest(TestCase):
    def trial(self,mode,fail=(),power=99):
        ready=list("abcdef")
        # d and f arrived later than a, but have higher priority.
        levels=dict(zip(ready,(2,1,3,1,2,1)))
        score=dict(zip(ready,(2,8,1,7,2,3)))
        accepted=[]
        def attempt(j):
            if j in fail:
                return False
            accepted.append(j)
            return True
        rows,reason=scan(ready,levels,mode,score.get,attempt,
                         lambda:"capacity" if len(accepted)>=power else None)
        return "".join(j for j,_ in rows),"".join(accepted),reason

    def test_priority_before_cost(self):
        self.assertEqual(self.trial("short"),("fdbaec","fdbaec","empty"))
        self.assertEqual(self.trial("fifo"),("bdfaec","bdfaec","empty"))

    def test_no_lower_level_even_after_backfill_succeeds(self):
        self.assertEqual(self.trial("backfill","b"),("bfd","fd","blocked"))
        self.assertEqual(self.trial("fifo","b"),("bdf","df","blocked"))
        self.assertEqual(self.trial("short","f"),("fdb","db","blocked"))

    def test_backfill_does_not_reorder_a_feasible_prefix(self):
        self.assertEqual(self.trial("backfill"),self.trial("fifo"))
        self.assertEqual(self.trial("backfill","d"),("bdf","bf","blocked"))
        self.assertEqual(self.trial("backfill","b",1),("bf","f","capacity"))

    def test_limits(self):
        self.assertEqual(self.trial("short",power=0),("","","capacity"))
        self.assertEqual(self.trial("fifo",power=2),("bd","bd","capacity"))
        self.assertEqual(scan([],{},"short",None,None,None),([],"empty"))
        self.assertEqual(scan(["a"],{"a":3},"fifo",None,None,lambda:"limit"),([],"limit"))

    def test_input_guards(self):
        with self.assertRaises(ValueError):
            self.trial("bad")
        with self.assertRaises(ValueError):
            scan(["j","j"],{},"fifo",None,None,None)

    def test_labels(self):
        for seed in m.SEEDS:
            b=m.generate("balanced",seed)
            for g in m.SCENARIOS:
                levels=m.generate(g,seed)
                self.assertEqual(Counter(levels.values()),dict(enumerate(m.COUNTS[g],1)))
                if g in ("fast","slow"):
                    self.assertEqual(levels,b)
            self.assertNotEqual(b,m.generate("balanced",seed+1))
        self.assertEqual(len(m.cells(dict(scenarios=m.SCENARIOS,seeds=m.SEEDS,policies=m.POLICIES))),240)

    def test_backfill_diagnostic(self):
        event=dict(ready=list("abcd"),levels=[1,1,1,2],
                   attempts=[["a",False],["c",True],["b",False]])
        x=cases(event,dict(a=1,b=1,c=3,d=2))
        for key in ("levels_3_to_1","early_launches","backfill_starts","promoted",
                    "changed_events","branch_events","initial_lower_ahead"):
            self.assertEqual(x[key],1)
        self.assertFalse(x["first_changed_events"])
        with self.assertRaises(ValueError):
            cases(dict(event,attempts=[["d",True]]),dict(a=1,b=1,c=3,d=2))
