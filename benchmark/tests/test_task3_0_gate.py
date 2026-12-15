import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from task3_0_gate import inspect


def option(i, job, gpu, host, idle, strict=True):
    return dict(i=i, job=job, net=[gpu]+[host]*5, idle=idle, strict=strict, move="htc", bystander_loss=0.)


class Task30Gate(unittest.TestCase):
    def test_same_target_and_cross_target_are_separate(self):
        data = dict(arena=0, kind="upgrade", feasible=[
            option(0, "a", 12, 1, .2), option(1, "b", 5, 4, .1),
            option(2, "c", 4, 3, .4), option(3, "d", 3, 30, .9, False)])
        result = inspect({}, data)
        self.assertEqual(result["valid"], 3)
        self.assertEqual(result["best"], 1)
        self.assertEqual(result["idle"], 2)
        self.assertEqual(result["gpu"], 0)
        self.assertTrue(result["beats_controls"])
        self.assertFalse(result["same_target"])
        data["feasible"][1]["job"] = "a"
        self.assertTrue(inspect({}, data)["same_card"])

    def test_skipping_upgrade_is_not_a_gain_from_a_new_plan(self):
        data = dict(arena=0, kind="upgrade", feasible=[option(0, "j", 1, -3, .5)])
        result = inspect({}, data)
        self.assertTrue(result["beats_arena"])
        self.assertFalse(result["beats_controls"])
        self.assertIsNone(result["best"])
        data["kind"] = "arrival"
        self.assertEqual(inspect({}, data)["best"], 0)

    def test_original_choice_must_be_strict(self):
        data = dict(arena=0, kind="upgrade", feasible=[
            option(0, "j", 5, 1, .5, False), option(1, "k", 2, 7, .3)])
        self.assertEqual(inspect({}, data), {})
