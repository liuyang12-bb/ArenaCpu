from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))

from task4_1_roles import classify, concentration, summarize


class Exposure(unittest.TestCase):
    def test_distinct_roles_even_on_recurrence(self):
        moves=[dict(donor="a",receiver="b"),dict(donor="b",receiver="c"),
               dict(donor="a",receiver="c")]
        self.assertEqual(list(classify("abcd",moves)),
                         [("a","donor",2,0),("b","both",1,1),("c","receiver",0,2),("d","neither",0,0)])
        with self.assertRaises(ValueError):
            list(classify("ab",moves))

    def test_nonparticipants_and_loss(self):
        items=[dict(role="donor",control_jct_s=200,saved_s=-100,queue_saved_s=10,gives=1,takes=0),
               dict(role="receiver",control_jct_s=800,saved_s=200,queue_saved_s=30,gives=0,takes=1)]
        result=summarize(items)
        self.assertEqual(result[0]["total_run_saved_s"],-110)
        self.assertIsNone(result[2]["mean_saved_s"])
        self.assertEqual(sum(x["contribution_pp"] for x in result),10)

    def test_reference_duration_tail(self):
        result=concentration([1]*100+[100])
        self.assertEqual(result["longest_count"],2)
        self.assertEqual(result["longest_share_pct"],50.5)
        self.assertEqual(result["p95_s"],1)
        with self.assertRaises(ValueError):
            concentration([0])
