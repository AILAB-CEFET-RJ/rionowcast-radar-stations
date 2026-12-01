from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from nowcasting.cli.prepare_b2c_oof_records import main


def frame(year: int) -> pd.DataFrame:
    return pd.DataFrame([{
        "experiment_id": "B2b", "year": year, "target_timestamp": f"{year}-01-01T00:00:00Z",
        "horizon": 4, "station_id": 1, "predicted_mm_15min": 2.0, "observed_mm_15min": 2.0,
        "is_observed": True, "goes_history_available": True, "c13_last_mean": 220.0,
        "c13_last_min": 210.0, "c13_history_mean": 219.0, "c13_delta": 1.0, "c13_trend": 0.5,
    }])


class PrepareB2cOofRecordsTests(unittest.TestCase):
    def test_rejects_selection_year(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path, output, summary = root / "2022.parquet", root / "out.parquet", root / "summary.json"
            frame(2022).to_parquet(input_path, index=False)
            with patch("sys.argv", ["prepare", "--inputs", str(input_path), "--output", str(output), "--summary", str(summary)]):
                with self.assertRaisesRegex(ValueError, "maximum-year"):
                    main()

    def test_concatenates_distinct_historical_years(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left, right, output, summary = root / "2019.parquet", root / "2020.parquet", root / "out.parquet", root / "summary.json"
            frame(2019).to_parquet(left, index=False)
            frame(2020).to_parquet(right, index=False)
            with patch("sys.argv", ["prepare", "--inputs", str(left), str(right), "--output", str(output), "--summary", str(summary)]):
                main()
            self.assertEqual(pd.read_parquet(output)["year"].tolist(), [2019, 2020])


if __name__ == "__main__":
    unittest.main()
