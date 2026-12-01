from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from nowcasting.goes_residual_calibration import apply_correction, eligible, fit_by_horizon


def records() -> pd.DataFrame:
    rows = []
    for horizon in (3, 4, 5):
        for index in range(12):
            prediction = 1.2 + index * 0.1
            rows.append({"experiment_id": "B2b", "year": 2021, "target_timestamp": "2021-01-01T00:00:00Z",
                         "horizon": horizon, "station_id": 1, "predicted_mm_15min": prediction,
                         "observed_mm_15min": prediction * (1.2 if horizon >= 4 else 1), "is_observed": True,
                         "goes_history_available": True, "c13_last_mean": 220 + index,
                         "c13_last_min": 210 + index, "c13_history_mean": 219 + index,
                         "c13_delta": index / 10, "c13_trend": index / 20})
    return pd.DataFrame(rows)


class GoesResidualCalibrationTests(unittest.TestCase):
    def test_gate_is_causal_and_does_not_use_observation(self):
        frame = records()
        gate = eligible(frame, minimum_horizon=4, minimum_prediction=1.0)
        self.assertEqual(int(gate.sum()), 24)
        changed = frame.copy()
        changed["observed_mm_15min"] = 999.0
        np.testing.assert_array_equal(gate, eligible(changed, minimum_horizon=4, minimum_prediction=1.0))

    def test_correction_leaves_out_of_gate_rows_unchanged(self):
        frame = records()
        models = fit_by_horizon(frame, alpha=1.0, minimum_horizon=4, minimum_prediction=1.0)
        corrected = apply_correction(frame, models, scale=1.0, minimum_horizon=4,
                                     minimum_prediction=1.0, experiment_id="B2c")
        low = frame["horizon"] == 3
        np.testing.assert_allclose(corrected.loc[low, "predicted_mm_15min"], frame.loc[low, "predicted_mm_15min"])
        self.assertTrue((corrected.loc[~low, "predicted_mm_15min"] != frame.loc[~low, "predicted_mm_15min"]).any())


if __name__ == "__main__":
    unittest.main()
