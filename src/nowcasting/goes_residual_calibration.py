"""Causal, gated residual correction of B2b forecasts using GOES C13."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLUMNS = ("predicted_log1p", "c13_last_mean", "c13_last_min", "c13_history_mean", "c13_delta", "c13_trend")
FROZEN_MODEL_SCHEMA_VERSION = 1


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


def freeze_models(models: dict[int, Pipeline]) -> dict[str, object]:
    """Return a JSON-serializable, explicit representation of fitted pipelines.

    The artifact stores model coefficients and scaling statistics, rather than a
    Python pickle. It can therefore be inspected, versioned and reconstructed
    without executing serialized code.
    """
    frozen: dict[str, object] = {}
    for horizon, model in sorted(models.items()):
        if list(model.named_steps) != ["scale", "ridge"]:
            raise ValueError("Modelo B2c incompatível: esperada pipeline scale+ridge.")
        scaler = model.named_steps["scale"]
        ridge = model.named_steps["ridge"]
        if not hasattr(scaler, "mean_") or not hasattr(ridge, "coef_"):
            raise ValueError("Modelo B2c não foi ajustado.")
        frozen[str(horizon)] = {
            "standard_scaler": {
                "mean": np.asarray(scaler.mean_, dtype=float).tolist(),
                "scale": np.asarray(scaler.scale_, dtype=float).tolist(),
                "var": np.asarray(scaler.var_, dtype=float).tolist(),
                "n_samples_seen": int(scaler.n_samples_seen_),
            },
            "ridge": {
                "alpha": float(ridge.alpha),
                "coef": np.asarray(ridge.coef_, dtype=float).tolist(),
                "intercept": float(ridge.intercept_),
            },
        }
    if not frozen:
        raise ValueError("Não há modelos B2c para congelar.")
    return frozen


def thaw_models(frozen: dict[str, object]) -> dict[int, Pipeline]:
    """Reconstruct fitted B2c pipelines from :func:`freeze_models` output."""
    models: dict[int, Pipeline] = {}
    expected_features = len(FEATURE_COLUMNS)
    for raw_horizon, raw_model in frozen.items():
        horizon = int(raw_horizon)
        if not isinstance(raw_model, dict):
            raise ValueError(f"Modelo congelado inválido no horizonte {horizon}.")
        scaler_data = raw_model.get("standard_scaler")
        ridge_data = raw_model.get("ridge")
        if not isinstance(scaler_data, dict) or not isinstance(ridge_data, dict):
            raise ValueError(f"Modelo congelado incompleto no horizonte {horizon}.")
        mean = np.asarray(scaler_data.get("mean"), dtype=float)
        scale = np.asarray(scaler_data.get("scale"), dtype=float)
        var = np.asarray(scaler_data.get("var"), dtype=float)
        coef = np.asarray(ridge_data.get("coef"), dtype=float)
        if any(values.shape != (expected_features,) or not np.isfinite(values).all()
               for values in (mean, scale, var, coef)) or np.any(scale <= 0):
            raise ValueError(f"Dimensões ou valores inválidos no horizonte {horizon}.")
        model = residual_model(float(ridge_data["alpha"]))
        scaler = model.named_steps["scale"]
        ridge = model.named_steps["ridge"]
        scaler.mean_ = mean
        scaler.scale_ = scale
        scaler.var_ = var
        scaler.n_features_in_ = expected_features
        scaler.feature_names_in_ = np.asarray(FEATURE_COLUMNS, dtype=object)
        scaler.n_samples_seen_ = int(scaler_data["n_samples_seen"])
        ridge.coef_ = coef
        ridge.intercept_ = float(ridge_data["intercept"])
        ridge.n_features_in_ = expected_features
        models[horizon] = model
    if not models:
        raise ValueError("Artefato B2c sem modelos por horizonte.")
    return models


def load_frozen_model(path: Path) -> tuple[dict[str, object], dict[int, Pipeline]]:
    """Load and validate a frozen B2c JSON artifact without fitting anything."""
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Não foi possível ler o artefato B2c: {path}") from error
    if not isinstance(artifact, dict) or artifact.get("schema_version") != FROZEN_MODEL_SCHEMA_VERSION:
        raise ValueError("Versão de esquema B2c congelado incompatível.")
    if artifact.get("model") != "B2c-causal-gated-B2b-GOES-C13-residual":
        raise ValueError("Artefato não descreve o corretor B2c esperado.")
    if tuple(artifact.get("feature_columns", ())) != FEATURE_COLUMNS:
        raise ValueError("Colunas de atributos do artefato B2c não são compatíveis.")
    gate = artifact.get("gate")
    if not isinstance(gate, dict):
        raise ValueError("Artefato B2c sem definição de gate.")
    try:
        minimum_horizon = int(gate["minimum_horizon"])
        minimum_prediction = float(gate["minimum_prediction_mm_15min"])
        scale = float(artifact["correction_scale"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Parâmetros operacionais inválidos no artefato B2c.") from error
    if minimum_horizon < 1 or minimum_prediction < 0 or not 0 <= scale <= 1:
        raise ValueError("Gate ou escala inválidos no artefato B2c.")
    frozen = artifact.get("models_by_horizon")
    if not isinstance(frozen, dict):
        raise ValueError("Artefato B2c sem modelos por horizonte.")
    return artifact, thaw_models(frozen)
