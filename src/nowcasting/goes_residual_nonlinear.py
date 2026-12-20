"""Low-capacity nonlinear, causal GOES residual correction for B2d."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from nowcasting.goes_residual_calibration import eligible, feature_matrix


def fit_by_horizon(records: pd.DataFrame, *, max_leaf_nodes: int, l2_regularization: float,
                   minimum_horizon: int, minimum_prediction: float) -> dict[int, HistGradientBoostingRegressor]:
    if max_leaf_nodes not in (3, 7) or l2_regularization not in (0.1, 1.0):
        raise ValueError("B2d aceita somente a grade pré-registrada de capacidade e regularização.")
    gate = eligible(records, minimum_horizon=minimum_horizon, minimum_prediction=minimum_prediction)
    observed = records["is_observed"].to_numpy(bool)
    horizons = records["horizon"].to_numpy(int)
    models = {}
    for horizon in sorted(set(horizons[gate & observed])):
        selected = gate & observed & (horizons == horizon)
        target = np.log1p(records.loc[selected, "observed_mm_15min"].to_numpy(float).clip(0)) - np.log1p(
            records.loc[selected, "predicted_mm_15min"].to_numpy(float).clip(0))
        model = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=1000, l2_regularization=l2_regularization,
            random_state=1000, early_stopping=False,
        ).fit(feature_matrix(records.loc[selected]), target)
        models[int(horizon)] = model
    if not models:
        raise ValueError("B2d não encontrou registros observados elegíveis.")
    return models


def apply_correction(records: pd.DataFrame, models: dict[int, HistGradientBoostingRegressor], *, scale: float,
                     minimum_horizon: int, minimum_prediction: float, experiment_id: str) -> pd.DataFrame:
    if scale not in (0.0, 0.5, 1.0):
        raise ValueError("B2d aceita somente as escalas pré-registradas 0, 0,5 ou 1.")
    result = records.copy()
    prediction = result["predicted_mm_15min"].to_numpy(float).clip(0)
    gate = eligible(result, minimum_horizon=minimum_horizon, minimum_prediction=minimum_prediction)
    horizons = result["horizon"].to_numpy(int)
    for horizon, model in models.items():
        selected = gate & (horizons == horizon)
        if selected.any() and scale:
            correction = model.predict(feature_matrix(result.loc[selected]))
            prediction[selected] = np.maximum(np.expm1(np.log1p(prediction[selected]) + scale * correction), 0.0)
    result["predicted_mm_15min"] = prediction
    result = result.drop(columns="experiment_id", errors="ignore")
    result.insert(0, "experiment_id", experiment_id)
    return result
