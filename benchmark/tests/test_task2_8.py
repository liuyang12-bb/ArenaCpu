"""Check external profile semantics and the offline resource bound."""

from itertools import product
import unittest

from tools.task2_8_prepare import DATA, read_json
from tools.task2_8_replay import ProfileEnvelope


class Task28ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = read_json(DATA / "synergy_profiles.json")
        cls.model = ProfileEnvelope(cls.catalog)

    def test_normalization_and_ram_sensitivity(self):
        reference = self.catalog["profiles"]
        self.assertAlmostEqual(reference["resnet18"]["reference_images_per_second"], 1920)
        self.assertEqual(self.model.saturation["shufflenet"], (12, 500))
        shuffle = self.model.points["shufflenet"]
        # At six cores the paired memory change has no effect. Once CPU is
        # available, the higher memory point enables the resource-rich rate.
        self.assertEqual(shuffle[6, 250], shuffle[6, 500])
        self.assertLess(shuffle[12, 250], shuffle[12, 500])
        self.assertEqual(shuffle[12, 500], 1)
        self.assertTrue(all(ram >= 250 for _, ram in shuffle))
        self.assertEqual(self.model.baseline("shufflenet", 12, 375), shuffle[12, 250])

    def test_bound_matches_enumeration_and_respects_fair_share(self):
        classes = ("resnet18", "resnet50", "shufflenet")
        for shares, fixed_ram in product((3, 5, 8), (True, False)):
            c, m = 6, 250
            points = [[(cpu, ram, speed) for (cpu, ram), speed in self.model.points[f].items()
                       if speed >= self.model.baseline(f, c, m) and (not fixed_ram or ram == m)]
                      for f in classes]
            brute = max(sum(x[2] for x in choices) for choices in product(*points)
                        if sum(x[0] for x in choices) <= shares * c and sum(x[1] for x in choices) <= shares * m)
            self.assertAlmostEqual(self.model.bound(classes, shares, c, m, fixed_memory=fixed_ram), brute)
        self.assertLess(self.model.bound(classes, 8, 6, 250, fixed_memory=True), 3)
        self.assertAlmostEqual(self.model.bound(classes, 8, 6, 250), 3)


if __name__ == "__main__":
    unittest.main()
