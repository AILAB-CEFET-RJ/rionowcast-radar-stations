"""Causal radar and station input materialization for one B2b shadow window."""
from __future__ import annotations

import numpy as np
import pandas as pd


def input_timestamps(input_end: pd.Timestamp, frames: int, minutes: int) -> pd.DatetimeIndex:
    timestamp = pd.Timestamp(input_end)
    if timestamp.tzinfo is None or frames <= 0 or minutes <= 0:
        raise ValueError("Timestamp UTC explícito, número de frames e resolução positiva são obrigatórios.")
    return pd.date_range(timestamp.tz_convert("UTC") - pd.Timedelta(minutes=minutes * (frames - 1)),
                         timestamp.tz_convert("UTC"), freq=f"{minutes}min")


def station_history(observations: pd.DataFrame, station_ids: list[int], timestamps: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Build log1p values/masks from already aligned causal station observations."""
    required = {"radar_timestamp", "station_id", "m15"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f"Observações: colunas ausentes: {sorted(missing)}")
    values = np.zeros((len(timestamps), len(station_ids)), dtype=np.float32)
    masks = np.zeros_like(values, dtype=bool)
    lookup_time = {timestamp: index for index, timestamp in enumerate(timestamps)}
    lookup_station = {station_id: index for index, station_id in enumerate(station_ids)}
    for row in observations.itertuples(index=False):
        time_index, station_index = lookup_time.get(row.radar_timestamp), lookup_station.get(int(row.station_id))
        if time_index is not None and station_index is not None:
            values[time_index, station_index] = np.log1p(max(float(row.m15), 0.0))
            masks[time_index, station_index] = True
    return values, masks
