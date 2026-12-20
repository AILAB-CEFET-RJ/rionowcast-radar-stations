from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from nowcasting.goes_residual_calibration import (
    apply_correction,
    eligible,
    fit_by_horizon,
    freeze_models,
    load_frozen_model,
    thaw_models,
)
from nowcasting.cli.apply_b2c_frozen_model import main as apply_frozen_main
from nowcasting.goes_residual_nonlinear import apply_correction as apply_b2d, fit_by_horizon as fit_b2d
from nowcasting.cli.calibrate_b2c_goes_residual import main as calibrate_main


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

    def test_frozen_models_round_trip_without_changing_predictions(self):
        frame = records()
        original = fit_by_horizon(frame, alpha=0.1, minimum_horizon=4, minimum_prediction=1.0)
        reconstructed = thaw_models(freeze_models(original))
        expected = apply_correction(frame, original, scale=1.0, minimum_horizon=4,
                                    minimum_prediction=1.0, experiment_id="B2c")
        actual = apply_correction(frame, reconstructed, scale=1.0, minimum_horizon=4,
                                  minimum_prediction=1.0, experiment_id="B2c")
        np.testing.assert_allclose(actual["predicted_mm_15min"], expected["predicted_mm_15min"])

    def test_fixed_cli_writes_inspectable_frozen_artifact(self):
        frame = records()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation, test = (root / f"{name}.parquet" for name in ("train", "validation", "test"))
            for path in (train, validation, test):
                frame.to_parquet(path, index=False)
            artifact = root / "B2c-v1.json"
            arguments = ["calibrate_b2c_goes_residual", "--train-records", str(train),
                         "--validation-records", str(validation), "--test-records", str(test),
                         "--fixed-ridge-alpha", "0.1", "--fixed-correction-scale", "1",
                         "--validation-output", str(root / "validation.parquet"),
                         "--test-output", str(root / "test.parquet"), "--summary", str(root / "summary.json"),
                         "--frozen-model-output", str(artifact)]
            with patch.object(sys, "argv", arguments):
                calibrate_main()
            saved = json.loads(artifact.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema_version"], 1)
            self.assertEqual(saved["selection"], "preselected")
            self.assertEqual(saved["ridge_alpha"], 0.1)
            self.assertEqual(set(saved["models_by_horizon"]), {"4", "5"})
            self.assertEqual(len(saved["fitted_only_on"]["sha256"]), 64)

    def test_frozen_cli_applies_artifact_without_targets(self):
        frame = records()
        models = fit_by_horizon(frame, alpha=0.1, minimum_horizon=4, minimum_prediction=1.0)
        artifact = {
            "schema_version": 1, "model": "B2c-causal-gated-B2b-GOES-C13-residual",
            "status": "frozen-candidate-v1", "feature_columns": ["predicted_log1p", "c13_last_mean", "c13_last_min", "c13_history_mean", "c13_delta", "c13_trend"],
            "gate": {"minimum_horizon": 4, "minimum_prediction_mm_15min": 1.0},
            "correction_scale": 1.0, "models_by_horizon": freeze_models(models),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, source, output, summary = (root / name for name in ("B2c-v1.json", "input.parquet", "output.parquet", "summary.json"))
            model.write_text(json.dumps(artifact), encoding="utf-8")
            # Operational input does not need observations or target-derived columns.
            frame.drop(columns=["observed_mm_15min", "is_observed"]).to_parquet(source, index=False)
            with patch.object(sys, "argv", ["apply_b2c_frozen_model", "--model", str(model),
                                             "--input-records", str(source), "--output", str(output),
                                             "--summary", str(summary)]):
                apply_frozen_main()
            applied = pd.read_parquet(output)
            report = json.loads(summary.read_text(encoding="utf-8"))
            self.assertEqual(report["calibration_performed"], False)
            self.assertEqual(report["rows_correctable"], 24)
            self.assertEqual(set(applied["experiment_id"]), {"B2c-v1-frozen"})
            self.assertEqual(load_frozen_model(model)[0]["status"], "frozen-candidate-v1")

    def test_b2d_keeps_out_of_gate_rows_identical(self):
        frame = records()
        models = fit_b2d(frame, max_leaf_nodes=3, l2_regularization=0.1,
                          minimum_horizon=4, minimum_prediction=1.0)
        corrected = apply_b2d(frame, models, scale=1.0, minimum_horizon=4,
                              minimum_prediction=1.0, experiment_id="B2d")
        low = frame["horizon"] == 3
        np.testing.assert_allclose(corrected.loc[low, "predicted_mm_15min"], frame.loc[low, "predicted_mm_15min"])


if __name__ == "__main__":
    unittest.main()
