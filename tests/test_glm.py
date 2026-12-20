from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nowcasting.glm import GlmFlashes, local_flash_features, parse_glm_lcfa_filename, select_causal_glm_files


UTC = timezone.utc


class GlmTests(unittest.TestCase):
    def test_parses_noaa_lcfa_filename(self):
        satellite, start, end = parse_glm_lcfa_filename(
            "OR_GLM-L2-LCFA_G16_s20220010000000_e20220010000200_c20220010000220.nc"
        )
        self.assertEqual(satellite, "GOES-16")
        self.assertEqual(start, datetime(2022, 1, 1, 0, 0, tzinfo=UTC))
        self.assertEqual(end, datetime(2022, 1, 1, 0, 0, 20, tzinfo=UTC))

    def test_selects_only_strictly_past_files_and_measures_coverage(self):
        target = datetime(2022, 1, 1, 0, 15, tzinfo=UTC)
        begin = target - timedelta(minutes=5)
        candidates = [
            (begin + timedelta(seconds=offset), begin + timedelta(seconds=offset + 60), Path(f"{offset}.nc"))
            for offset in range(0, 300, 60)
        ]
        candidates.append((target, target + timedelta(seconds=20), Path("future.nc")))
        coverage = select_causal_glm_files(candidates, target, window_minutes=5)
        self.assertEqual(len(coverage.files), 5)
        self.assertEqual(coverage.covered_seconds, 300.0)
        self.assertEqual(coverage.missing_seconds, 0.0)
        self.assertEqual(coverage.causal_errors, 0)

    def test_reports_a_gap_in_the_requested_history(self):
        target = datetime(2022, 1, 1, 0, 15, tzinfo=UTC)
        begin = target - timedelta(minutes=5)
        candidates = [
            (begin, begin + timedelta(seconds=120), Path("a.nc")),
            (begin + timedelta(seconds=180), target, Path("b.nc")),
        ]
        coverage = select_causal_glm_files(candidates, target, window_minutes=5)
        self.assertEqual(coverage.covered_seconds, 240.0)
        self.assertEqual(coverage.missing_seconds, 60.0)

    def test_aggregates_only_past_local_flashes(self):
        target = datetime(2022, 1, 1, 0, 15, tzinfo=UTC)
        flashes = GlmFlashes(
            time_seconds=np.array([target.timestamp() - 60, target.timestamp() - 600, target.timestamp() + 1]),
            latitude=np.array([-22.95, -22.95, -22.95]),
            longitude=np.array([-43.25, -43.25, -43.25]),
            energy_joules=np.array([2.0, 3.0, 5.0]),
            quality_flag=np.array([0, 3, 0]),
        )
        row = local_flash_features(flashes, {1: (-22.95, -43.25)}, target, [5, 15], radius_km=2.0)[0]
        self.assertEqual(row["flash_count_5m"], 1)
        self.assertEqual(row["flash_good_count_5m"], 1)
        self.assertEqual(row["flash_count_15m"], 2)
        self.assertEqual(row["flash_good_count_15m"], 1)
        self.assertEqual(row["flash_energy_joules_15m"], 5.0)


if __name__ == "__main__":
    unittest.main()
