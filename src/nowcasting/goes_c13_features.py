"""Causal local GOES C13 features for station-level forecast records."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = ("c13_last_mean", "c13_last_min", "c13_history_mean", "c13_delta", "c13_trend")


@dataclass
class GoesYear:
    timestamps: pd.DatetimeIndex
    timestamp_index: dict[pd.Timestamp, int]
    frames: np.memmap
    available: np.ndarray
    normalization: dict


def load_station_pixels(mapping_path: str | Path, height: int, width: int, *,
                        height_orig: int = 656, width_orig: int = 654) -> tuple[np.ndarray, list[int]]:
    """Map station pixels to a GOES/radar grid without loading a torch dataset."""
    with Path(mapping_path).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"station_id", "pixel_i", "pixel_j"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{mapping_path}: esperadas colunas {sorted(required)}.")
    station_ids = [int(row["station_id"]) for row in rows]
    pixels = np.asarray([(int(np.rint(float(row["pixel_i"]) * height / height_orig)),
                          int(np.rint(float(row["pixel_j"]) * width / width_orig))) for row in rows], dtype=np.int64)
    if ((pixels[:, 0] < 0) | (pixels[:, 0] >= height) | (pixels[:, 1] < 0) | (pixels[:, 1] >= width)).any():
        raise ValueError(f"{mapping_path}: estação fora da grade {height}x{width}.")
    if len(set(map(tuple, pixels))) != len(pixels):
        raise ValueError("Duas ou mais estações ocupam o mesmo pixel nesta resolução.")
    return pixels, station_ids


def load_goes_year(dataset_root: Path, year: int, goes_subdirectory: str = "goes16") -> GoesYear:
    year_dir = dataset_root / f"year={year}"
    radar_metadata = json.loads((year_dir / "metadata.json").read_text(encoding="utf-8"))
    goes_dir = year_dir / goes_subdirectory
    metadata = json.loads((goes_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("channels") != ["C13"]:
        raise ValueError(f"{year}: este corretor requer C13 isolado; recebeu {metadata.get('channels')!r}.")
    shape = tuple(metadata["shape"])
    timestamps = pd.to_datetime(np.load(year_dir / radar_metadata.get("timestamps_file", "radar_timestamps.npy"), allow_pickle=False), utc=True, errors="raise")
    if len(timestamps) != shape[0]:
        raise ValueError(f"{year}: eixo temporal GOES incompatível com o tensor.")
    availability = np.load(goes_dir / metadata.get("availability_file", "goes_available.npy"), allow_pickle=False).astype(bool)
    if len(availability) != len(timestamps):
        raise ValueError(f"{year}: disponibilidade GOES incompatível com o eixo temporal.")
    return GoesYear(timestamps, {timestamp: index for index, timestamp in enumerate(timestamps)},
                    np.memmap(goes_dir / metadata.get("frames_file", "goes_frames.dat"),
                              dtype=np.dtype(metadata.get("dtype", "float32")), mode="r", shape=shape),
                    availability, metadata.get("normalization", {}))


def local_c13_features(history: np.ndarray, pixels: np.ndarray, radius: int) -> np.ndarray:
    """Return mean/min/history mean/delta/slope from a supplied causal history."""
    if history.ndim != 4 or history.shape[-1] != 1:
        raise ValueError("history deve ter forma [tempo, altura, largura, 1].")
    if radius < 0:
        raise ValueError("radius não pode ser negativo.")
    steps, height, width, _ = history.shape
    values = np.empty((steps, len(pixels)), dtype=np.float32)
    last_min = np.empty(len(pixels), dtype=np.float32)
    for station, (row, column) in enumerate(pixels):
        row_start, row_stop = max(0, int(row) - radius), min(height, int(row) + radius + 1)
        col_start, col_stop = max(0, int(column) - radius), min(width, int(column) + radius + 1)
        patch = history[:, row_start:row_stop, col_start:col_stop, 0]
        values[:, station] = np.nanmean(patch, axis=(1, 2))
        last_min[station] = np.nanmin(patch[-1])
    times = np.arange(steps, dtype=np.float32)
    centered = times - times.mean()
    slope = centered @ values / np.square(centered).sum()
    return np.column_stack((values[-1], last_min, values.mean(axis=0), values[-1] - values[0], slope)).astype(np.float32)


def annotate_causal_c13(records: pd.DataFrame, dataset_root: Path, pixels: np.ndarray, station_ids: list[int],
                         *, history_frames: int, radius: int, goes_subdirectory: str = "goes16",
                         goes_subdirectory_after: str | None = None,
                         goes_transition_utc: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """Attach features available at each forecast's last input instant; targets are never read."""
    required = {"year", "target_timestamp", "horizon", "station_id", "predicted_mm_15min"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"forecast: colunas ausentes: {sorted(missing)}")
    if history_frames <= 1:
        raise ValueError("history_frames deve ser ao menos 2.")
    if (goes_subdirectory_after is None) != (goes_transition_utc is None):
        raise ValueError("Fonte GOES posterior e instante de transição devem ser informados juntos.")
    result = records.copy()
    result["target_timestamp"] = pd.to_datetime(result["target_timestamp"], utc=True, errors="raise")
    result["year"] = result["year"].astype(int)
    result["horizon"] = result["horizon"].astype(int)
    if (result["horizon"] <= 0).any():
        raise ValueError("horizon deve ser positivo.")
    result["input_timestamp"] = result["target_timestamp"] - pd.to_timedelta(15 * result["horizon"], unit="min")
    result["goes_subdirectory_used"] = goes_subdirectory
    if goes_subdirectory_after:
        result.loc[result["input_timestamp"] >= goes_transition_utc, "goes_subdirectory_used"] = goes_subdirectory_after
    result["goes_history_available"] = False
    for name in FEATURE_COLUMNS:
        result[name] = np.nan
    station_index = {station_id: index for index, station_id in enumerate(station_ids)}
    if set(result["station_id"].unique()) - set(station_index):
        raise ValueError("forecast contém estação ausente do mapeamento informado.")
    cache: dict[tuple[int, str], GoesYear] = {}
    for year, indexes in result.groupby("year").groups.items():
        for (source, input_time), rows in result.loc[indexes].groupby(["goes_subdirectory_used", "input_timestamp"], sort=False).groups.items():
            key = (year, source)
            if key not in cache:
                cache[key] = load_goes_year(dataset_root, year, source)
            current = cache[key]
            frame = current.timestamp_index.get(input_time)
            if frame is None or frame < history_frames - 1 or not current.available[frame - history_frames + 1:frame + 1].all():
                continue
            features = local_c13_features(current.frames[frame - history_frames + 1:frame + 1], pixels, radius)
            positions = result.loc[rows, "station_id"].map(station_index).to_numpy()
            chosen = features[positions]
            finite = np.isfinite(chosen).all(axis=1)
            selected = np.asarray(rows)[finite]
            result.loc[selected, "goes_history_available"] = True
            result.loc[selected, list(FEATURE_COLUMNS)] = chosen[finite]
    summary = {
        "scope": "causal C13 feature enrichment; no target access, fitting or selection",
        "rows": int(len(result)), "rows_with_complete_causal_c13_history": int(result["goes_history_available"].sum()),
        "history_frames": history_frames, "neighborhood_radius": radius,
        "rows_by_source": {str(name): int(count) for name, count in result["goes_subdirectory_used"].value_counts().items()},
        "available_rows_by_source": {str(name): int(count) for name, count in result.loc[result["goes_history_available"], "goes_subdirectory_used"].value_counts().items()},
        "normalization_by_year_and_source": {f"{year}/{source}": item.normalization for (year, source), item in cache.items()},
    }
    return result, summary
