from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from nowcasting.b2b_inference import b2b_records, predict_b2b


class ConstantModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), self.value, dtype=np.float32)


class B2bInferenceTests(unittest.TestCase):
    def test_predict_blends_optical_readout_and_causal_persistence(self):
        frames = np.zeros((2, 3, 3, 3), dtype=np.uint8)
        history = np.log1p(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        masks = np.array([[True, False], [True, True]])
        pixels = np.array([[0, 0], [2, 2]])
        optical = np.ones((2, 3, 3), dtype=np.float32)
        with patch("nowcasting.b2b_inference.extrapolate_visual_echo", return_value=(optical, False)):
            prediction, fallback, missing = predict_b2b(
                frames, history, masks, pixels, [ConstantModel(np.log1p(5.0)), ConstantModel(np.log1p(6.0))],
                optical_weight=0.6, radius=0,
            )
        np.testing.assert_allclose(prediction, [[4.2, 4.6], [4.8, 5.2]], rtol=1e-6)
        self.assertFalse(fallback)
        self.assertEqual(missing, 0)

    def test_records_have_no_target_columns_and_use_future_timestamps(self):
        records = b2b_records(np.array([[1.0, 2.0], [3.0, 4.0]]), [10, 11],
                              pd.Timestamp("2026-01-01T00:00:00Z"), experiment_id="B2b")
        self.assertEqual(len(records), 4)
        self.assertNotIn("observed_mm_15min", records.columns)
        self.assertEqual(records.loc[0, "target_timestamp"], "2026-01-01T00:15:00+00:00")
        self.assertEqual(records.loc[3, "horizon"], 2)


if __name__ == "__main__":
    unittest.main()
