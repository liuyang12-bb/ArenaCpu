from pathlib import Path
import sys
from types import SimpleNamespace as Obj
from unittest import TestCase

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from task4_2_priority import reorder
from task4_2_priority_check import audit_order,summarize


class Queue(TestCase):
    def test_do_not_cross_blockers_or_active_jobs(self):
        jobs=[Obj(uuid=j,is_opportunism=j=="c",is_blocker=j in "abd") for j in "abcdefg"]
        pending=[j for j in jobs if j.uuid!="c"]
        weight=dict(a=4,b=2,c=4,d=1,e=2,f=2,g=1)
        result=reorder(jobs,pending,lambda j:weight[j.uuid])
        self.assertEqual("".join(x.uuid for x in result),"bacdgef")
        self.assertEqual([x.uuid for x in jobs],list("abcdefg"))
        with self.assertRaises(ValueError):
            reorder(jobs,pending[:-1],lambda j:0)

    def test_verify_seconds_rights_and_order(self):
        event=dict(before=[("a","blocker",2),("b","blocker",1),("c","active",None),
                           ("d","pending",.5)],after=list("bacd"))
        def check():
            return audit_order(event,set("abd"),{"c"},dict(a=2,b=1,d=.5))
        self.assertEqual(check(),1)
        event["after"]=list("dbca")
        with self.assertRaises(ValueError):
            check()
        event["after"]=list("bacd")
        event["before"][0]=("a","blocker",4)
        with self.assertRaises(ValueError):
            check()

    def test_one_window_has_no_interval(self):
        from unittest.mock import patch
        jobs={1:[dict(jct_s=300,queue_s=0,job="job1")]}
        baseline={1:[dict(jct_s=600,queue_s=300,job="job1")]}
        with patch("task4_2_priority_check.auditor.same_inputs"):
            summary,detail=summarize(dict(policy="priority",control="balance"),jobs,baseline)
        self.assertEqual(summary["gain_pct"],50.)
        self.assertEqual(summary["mean_queue_saved_s"],300.)
        self.assertEqual(detail[0]["saved_s"],300.)
        self.assertIsNone(summary["lo95"])
        self.assertIsNone(summary["hi95"])
