from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
MODULE_PATH = PROJECT_ROOT / "scripts" / "analysis" / "analyze_b2b_goes_residuals.py"
SPEC = importlib.util.spec_from_file_location("analyze_b2b_goes_residuals", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
local_c13_features = MODULE.local_c13_features

from nowcasting.goes_c13_features import local_c13_features as operational_local_c13_features


class B2bGoesResidualTests(unittest.TestCase):
    def test_local_features_use_only_the_given_causal_history(self):
        history = np.zeros((3, 4, 4, 1), dtype=np.float32)
        history[0, :, :, 0] = 1.0
        history[1, :, :, 0] = 2.0
        history[2, :, :, 0] = 3.0

        features = local_c13_features(history, np.array([[2, 2]]), radius=1)

        self.assertEqual(features.shape, (1, 5))
        np.testing.assert_allclose(features[0], [3.0, 3.0, 2.0, 2.0, 1.0])

    def test_local_features_clip_neighborhood_at_the_grid_border(self):
        history = np.ones((2, 3, 3, 1), dtype=np.float32)
        history[-1, 0, 0, 0] = 5.0

        features = local_c13_features(history, np.array([[0, 0]]), radius=1)

        self.assertEqual(features.shape, (1, 5))
        self.assertAlmostEqual(features[0, 0], 2.0)
        self.assertAlmostEqual(features[0, 1], 1.0)

    def test_operational_features_match_diagnostic_implementation(self):
        history = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4, 1)
        pixels = np.array([[0, 0], [2, 3]])
        np.testing.assert_allclose(operational_local_c13_features(history, pixels, radius=1),
                                   local_c13_features(history, pixels, radius=1))


if __name__ == "__main__":
    unittest.main()
