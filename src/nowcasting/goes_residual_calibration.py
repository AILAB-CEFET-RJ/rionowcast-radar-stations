"""Causal, gated residual correction of B2b forecasts using GOES C13."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLUMNS = ("predicted_log1p", "c13_last_mean", "c13_last_min", "c13_history_mean", "c13_delta", "c13_trend")


def eligible(records: pd.DataFrame, *, minimum_horizon: int, minimum_prediction: float) -> np.ndarray:
    """Return the operational gate; it deliberately does not inspect targets."""
    required = {"horizon", "predicted_mm_15min", "goes_history_available", *FEATURE_COLUMNS[1:]}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Registros GOES: colunas ausentes: {sorted(missing)}")
    features_finite = records.loc[:, FEATURE_COLUMNS[1:]].notna().all(axis=1).to_numpy()
    return ((records["horizon"].to_numpy(int) >= minimum_horizon)
            & (records["predicted_mm_15min"].to_numpy(float) > minimum_prediction)
            & records["goes_history_available"].to_numpy(bool) & features_finite)


def feature_matrix(records: pd.DataFrame) -> pd.DataFrame:
    result = records.loc[:, FEATURE_COLUMNS[1:]].copy()
    result.insert(0, "predicted_log1p", np.log1p(records["predicted_mm_15min"].to_numpy(float).clip(0)))
    return result


def residual_model(alpha: float) -> Pipeline:
    if alpha <= 0:
        raise ValueError("alpha deve ser positivo.")
    return Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=alpha, solver="lsqr")),
    ])


def fit_by_horizon(records: pd.DataFrame, *, alpha: float, minimum_horizon: int,
                   minimum_prediction: float) -> dict[int, Pipeline]:
    """Fit log1p residual models using only observed, causally eligible records."""
    required = {"is_observed", "observed_mm_15min", "horizon"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Registros de treino: colunas ausentes: {sorted(missing)}")
    gate = eligible(records, minimum_horizon=minimum_horizon, minimum_prediction=minimum_prediction)
    observed = records["is_observed"].to_numpy(bool)
    models: dict[int, Pipeline] = {}
    for horizon in sorted(records.loc[gate & observed, "horizon"].unique()):
        selection = gate & observed & (records["horizon"].to_numpy(int) == horizon)
        if not selection.any():
            continue
        target = (np.log1p(records.loc[selection, "observed_mm_15min"].to_numpy(float).clip(0))
                  - np.log1p(records.loc[selection, "predicted_mm_15min"].to_numpy(float).clip(0)))
        current = residual_model(alpha)
        current.fit(feature_matrix(records.loc[selection]), target)
        models[int(horizon)] = current
    if not models:
        raise ValueError("Não há registros observados elegíveis para treinar o corretor GOES.")
    return models


def apply_correction(records: pd.DataFrame, models: dict[int, Pipeline], *, scale: float,
                     minimum_horizon: int, minimum_prediction: float, experiment_id: str) -> pd.DataFrame:
    """Apply a fixed correction; unavailable C13 and out-of-gate rows stay identical to B2b."""
    if not 0 <= scale <= 1:
        raise ValueError("scale deve estar no intervalo [0, 1].")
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
