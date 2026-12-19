"""One-window causal B2b inference for the operational shadow pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nowcasting.optical_flow import extrapolate_visual_echo, station_echo_features, station_persistence_from_history


def load_frozen_b2b(model_path: Path, configuration_path: Path) -> tuple[list, dict]:
    """Load the trusted local B2b Ridge artifact and validate fixed settings."""
    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
    if configuration.get("fixed_ridge_alpha") != 10.0 or configuration.get("fixed_blend_weight") != 0.6:
        raise ValueError("A configuração B2b não é o artefato operacional fixo alpha=10, peso=0,6.")
    models = joblib.load(model_path)
    step = int(configuration.get("step", 0))
    if not isinstance(models, list) or len(models) != step:
        raise ValueError("Readouts Ridge B2b incompatíveis com o número de horizontes configurado.")
    return models, configuration


def predict_b2b(frames_rgb: np.ndarray, station_history_log1p: np.ndarray, station_history_mask: np.ndarray,
                station_pixels: np.ndarray, models: list, *, optical_weight: float, radius: int) -> tuple[np.ndarray, bool, int]:
    """Return B2b precipitation [horizon, station] from causal input only."""
    frames = np.asarray(frames_rgb)
    history = np.asarray(station_history_log1p, dtype=np.float32)
    masks = np.asarray(station_history_mask, dtype=bool)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] != len(models):
        raise ValueError("B2b requer cinco frames RGB [tempo, altura, largura, 3].")
    if history.shape != masks.shape or history.shape != (len(models), len(station_pixels)):
        raise ValueError("Histórico causal de estações incompatível com o B2b.")
    if not 0 <= optical_weight <= 1 or radius < 0:
        raise ValueError("Peso de fluxo ou raio inválido.")
    optical_echo, fallback = extrapolate_visual_echo(frames, len(models))
    local = station_echo_features(optical_echo, station_pixels, radius)
    station_index = np.broadcast_to(np.arange(len(station_pixels), dtype=np.float32), local.shape[:2])[..., None]
    features = np.concatenate((local, station_index), axis=-1).reshape(-1, 4)
    optical_log = np.empty(len(features), dtype=np.float32)
    stations = len(station_pixels)
    for horizon, model in enumerate(models):
        selected = np.arange(horizon * stations, len(features), len(models) * stations)[:, None] + np.arange(stations)
        expanded = selected.reshape(-1)
        optical_log[expanded] = model.predict(features[expanded])
    persistence_log, missing_history = station_persistence_from_history(history, masks, len(models))
    optical_mm = np.maximum(np.expm1(optical_log.reshape(len(models), stations)), 0.0)
    persistence_mm = np.maximum(np.expm1(persistence_log), 0.0)
    return optical_weight * optical_mm + (1.0 - optical_weight) * persistence_mm, fallback, missing_history


def b2b_records(prediction_mm: np.ndarray, station_ids: list[int], input_timestamp: pd.Timestamp, *, experiment_id: str) -> pd.DataFrame:
    """Create target-free, canonical B2b records from a one-window forecast."""
    timestamp = pd.Timestamp(input_timestamp)
    if timestamp.tzinfo is None:
        raise ValueError("input_timestamp deve explicitar UTC.")
    timestamp = timestamp.tz_convert("UTC")
    prediction = np.asarray(prediction_mm, dtype=float)
    if prediction.ndim != 2 or prediction.shape[1] != len(station_ids) or not np.isfinite(prediction).all():
        raise ValueError("Previsão B2b inválida.")
    rows = []
    for horizon in range(prediction.shape[0]):
        target = timestamp + pd.Timedelta(minutes=15 * (horizon + 1))
        for station_index, station_id in enumerate(station_ids):
            rows.append({"experiment_id": experiment_id, "year": int(target.year),
                         # Canonical forecast records use an offset-free ISO string;
                         # UTC is established by the operational input contract.
                         "target_timestamp": target.strftime("%Y-%m-%dT%H:%M:%S"), "horizon": horizon + 1,
                         "station_id": int(station_id),
                         "predicted_mm_15min": float(max(prediction[horizon, station_index], 0.0))})
    return pd.DataFrame(rows)
