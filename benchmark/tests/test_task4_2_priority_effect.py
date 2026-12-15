from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import task4_2_priority_effect as module


class RestartEffects(TestCase):
    def test_weighted_levels_and_cutoff(self):
        row={k:1 for k in module.INPUTS}
        row.update(jct_s=1200,queue_s=300)
        samples=module.pack([row,dict(row,job=2,jct_s=300,queue_s=0)],3)
        self.assertEqual(module.metrics(list(samples.values())),
                         dict(mean_jct=750,p95_jct=1200,mean_queue=150,submission=450))
        for invalid in ([row,row],[dict(row,arrive_round=3)],[dict(row,queue_s=1500)]):
            with self.assertRaises(ValueError):
                module.pack(invalid,3)

    def test_nearest_rank(self):
        self.assertEqual(module.metrics([(i,0,i) for i in range(1,21)])["p95_jct"],19)

    def test_supplement_hashes_required(self):
        with patch.object(module,"read_json",return_value=dict(complete_matrix=True,
                budget_violations=0,rate_mismatches=0,freeze_sha256="old")), \
             patch.object(module,"digest",return_value="new"):
            with self.assertRaises(ValueError):
                module.audit(Path("."))
