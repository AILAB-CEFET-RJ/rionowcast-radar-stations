from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from nowcasting.operational_shadow_inputs import input_timestamps, station_history


class OperationalShadowInputsTests(unittest.TestCase):
    def test_history_uses_only_explicit_aligned_observations(self):
        timestamps = input_timestamps(pd.Timestamp("2026-01-01T01:00:00Z"), 2, 15)
        observations = pd.DataFrame({"radar_timestamp": [timestamps[0], timestamps[1]],
                                     "station_id": [1, 2], "m15": [2.0, 3.0]})
        values, masks = station_history(observations, [1, 2], timestamps)
        np.testing.assert_allclose(values, [[np.log1p(2), 0], [0, np.log1p(3)]])
        np.testing.assert_array_equal(masks, [[True, False], [False, True]])

    def test_input_timestamps_are_consecutive_and_end_at_requested_window(self):
        values = input_timestamps(pd.Timestamp("2026-01-01T01:00:00Z"), 5, 15)
        self.assertEqual(values[0], pd.Timestamp("2026-01-01T00:00:00Z"))
        self.assertEqual(values[-1], pd.Timestamp("2026-01-01T01:00:00Z"))


if __name__ == "__main__":
    unittest.main()
