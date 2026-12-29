import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marin_speedrun.baseline import project


class ScalingTests(unittest.TestCase):
    def test_inverse_power(self):
        result = project([(1, 2), (2, 1.5), (4, 1.25)], 1, 8)
        self.assertAlmostEqual(result["slope"], -1)
        self.assertAlmostEqual(result["projected_bpb"], 1.125)

    def test_unidentifiable_fit(self):
        with self.assertRaises(ValueError):
            project([(1, 2)] * 3, 1, 8)

    def test_invalid_floor(self):
        with self.assertRaises(ValueError):
            project([(1, 2), (2, 1.5), (4, 1.25)], 1.25, 8)
