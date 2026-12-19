#!/usr/bin/env python3
"""Describe whether causal GOES C13 features track residuals of B2b.

This is a diagnostic, not a forecast model or a model-selection procedure.  It
attaches features available at the last input time of each B2b forecast and
uses the same five-scene availability rule that a future GOES control must use.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nowcasting.goes_c13_features import load_station_pixels


FEATURE_COLUMNS = (
    "c13_last_mean", "c13_last_min", "c13_history_mean", "c13_delta", "c13_trend",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Anexa C13 causal aos resíduos B2b; análise descritiva, não seleção de modelo."
    )
    parser.add_argument("--forecast", type=Path, required=True, help="Parquet canônico B2b.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--mapping-height-orig", type=int, default=654)
    parser.add_argument("--mapping-width-orig", type=int, default=656)
    parser.add_argument("--history-frames", type=int, default=5)
    parser.add_argument("--neighborhood-radius", type=int, default=2)
    parser.add_argument("--goes-subdirectory", default="goes16",
                        help="Subdiretório GOES por ano (por exemplo, goes16 ou goes19).")
    parser.add_argument("--goes-subdirectory-after",
                        help="Fonte GOES usada a partir de --goes-transition-utc, inclusive.")
    parser.add_argument("--goes-transition-utc",
                        help="Timestamp UTC de transição de fonte; requer --goes-subdirectory-after.")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


@dataclass
class GoesYear:
    timestamps: pd.DatetimeIndex
    timestamp_index: dict[pd.Timestamp, int]
    frames: np.memmap
    available: np.ndarray
    normalization: dict


def load_goes_year(dataset_root: Path, year: int, goes_subdirectory: str = "goes16") -> GoesYear:
    year_dir = dataset_root / f"year={year}"
    radar_metadata = json.loads((year_dir / "metadata.json").read_text(encoding="utf-8"))
    goes_dir = year_dir / goes_subdirectory
    metadata = json.loads((goes_dir / "metadata.json").read_text(encoding="utf-8"))
    channels = metadata.get("channels")
    if channels != ["C13"]:
        raise ValueError(f"{year}: este diagnóstico requer C13 isolado; recebeu {channels!r}.")
    shape = tuple(metadata["shape"])
    timestamps = pd.to_datetime(
        np.load(year_dir / radar_metadata.get("timestamps_file", "radar_timestamps.npy"), allow_pickle=False),
        utc=True,
        errors="raise",
    )
    if len(timestamps) != shape[0]:
        raise ValueError(f"{year}: eixo temporal GOES incompatível com o tensor.")
    availability = np.load(
        goes_dir / metadata.get("availability_file", "goes_available.npy"), allow_pickle=False,
    ).astype(bool)
    if len(availability) != len(timestamps):
        raise ValueError(f"{year}: disponibilidade GOES incompatível com o eixo temporal.")
    frames = np.memmap(
        goes_dir / metadata.get("frames_file", "goes_frames.dat"),
        dtype=np.dtype(metadata.get("dtype", "float32")), mode="r", shape=shape,
    )
    return GoesYear(
        timestamps=timestamps,
        timestamp_index={timestamp: index for index, timestamp in enumerate(timestamps)},
        frames=frames,
        available=availability,
        normalization=metadata.get("normalization", {}),
    )


def local_c13_features(history: np.ndarray, pixels: np.ndarray, radius: int) -> np.ndarray:
    """Return mean/min/history mean/delta/slope for [time, H, W, 1] C13 data."""
    if history.ndim != 4 or history.shape[-1] != 1:
        raise ValueError("history deve ter forma [tempo, altura, largura, 1].")
    if radius < 0:
        raise ValueError("radius não pode ser negativo.")
    steps, height, width, _ = history.shape
    values = np.empty((steps, len(pixels)), dtype=np.float32)
    for station, (row, column) in enumerate(pixels):
        row_start, row_stop = max(0, int(row) - radius), min(height, int(row) + radius + 1)
        col_start, col_stop = max(0, int(column) - radius), min(width, int(column) + radius + 1)
        values[:, station] = np.nanmean(history[:, row_start:row_stop, col_start:col_stop, 0], axis=(1, 2))
    times = np.arange(steps, dtype=np.float32)
    centered = times - times.mean()
    slope = centered @ values / np.square(centered).sum()
    last = values[-1]
    last_min = np.empty(len(pixels), dtype=np.float32)
    for station, (row, column) in enumerate(pixels):
        row_start, row_stop = max(0, int(row) - radius), min(height, int(row) + radius + 1)
        col_start, col_stop = max(0, int(column) - radius), min(width, int(column) + radius + 1)
        last_min[station] = np.nanmin(history[-1, row_start:row_stop, col_start:col_stop, 0])
    return np.column_stack((last, last_min, values.mean(axis=0), last - values[0], slope)).astype(np.float32)


def annotate_records(
    records: pd.DataFrame, dataset_root: Path, pixels: np.ndarray, station_ids: list[int],
    history_frames: int, radius: int, goes_subdirectory: str = "goes16",
    goes_subdirectory_after: str | None = None, goes_transition_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict]:
    required = {"year", "target_timestamp", "horizon", "station_id", "predicted_mm_15min", "observed_mm_15min", "is_observed"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"forecast: colunas ausentes: {sorted(missing)}")
    if history_frames <= 1:
        raise ValueError("--history-frames deve ser ao menos 2.")
    if (goes_subdirectory_after is None) != (goes_transition_utc is None):
        raise ValueError("--goes-subdirectory-after e --goes-transition-utc devem ser informados juntos.")
    result = records.copy()
    result["target_timestamp"] = pd.to_datetime(result["target_timestamp"], utc=True, errors="raise")
    result["year"] = result["year"].astype(int)
    result["horizon"] = result["horizon"].astype(int)
    if (result["horizon"] <= 0).any():
        raise ValueError("horizon deve ser positivo.")
    result["input_timestamp"] = result["target_timestamp"] - pd.to_timedelta(15 * result["horizon"], unit="min")
    result["goes_subdirectory_used"] = goes_subdirectory
    if goes_subdirectory_after is not None:
        result.loc[result["input_timestamp"] >= goes_transition_utc, "goes_subdirectory_used"] = goes_subdirectory_after
    result["goes_history_available"] = False
    for name in FEATURE_COLUMNS:
        result[name] = np.nan

    station_index = {station_id: index for index, station_id in enumerate(station_ids)}
    if set(result["station_id"].unique()) - set(station_index):
        raise ValueError("forecast contém estação ausente do mapeamento informado.")
    cache: dict[tuple[int, str], GoesYear] = {}
    feature_rows = 0
    for year, indexes in result.groupby("year").groups.items():
        for (source_subdirectory, input_time), rows in result.loc[indexes].groupby(
            ["goes_subdirectory_used", "input_timestamp"], sort=False,
        ).groups.items():
            cache_key = (year, source_subdirectory)
            if cache_key not in cache:
                cache[cache_key] = load_goes_year(dataset_root, year, source_subdirectory)
            current = cache[cache_key]
            frame = current.timestamp_index.get(input_time)
            if frame is None or frame < history_frames - 1:
                continue
            history_indexes = slice(frame - history_frames + 1, frame + 1)
            if not current.available[history_indexes].all():
                continue
            features = local_c13_features(current.frames[history_indexes], pixels, radius)
            station_positions = result.loc[rows, "station_id"].map(station_index).to_numpy()
            chosen = features[station_positions]
            finite = np.isfinite(chosen).all(axis=1)
            selected = np.asarray(rows)[finite]
            if not len(selected):
                continue
            result.loc[selected, "goes_history_available"] = True
            result.loc[selected, list(FEATURE_COLUMNS)] = chosen[finite]
            feature_rows += len(selected)

    valid = result["goes_history_available"] & result["is_observed"].astype(bool)
    result["residual_log1p"] = np.log1p(result["observed_mm_15min"].clip(lower=0)) - np.log1p(
        result["predicted_mm_15min"].clip(lower=0)
    )
    correlations = {
        name: float(result.loc[valid, [name, "residual_log1p"]].corr(method="spearman").iloc[0, 1])
        for name in FEATURE_COLUMNS
    }
    summary = {
        "scope": "descriptive residual diagnostic; no model fitting or selection",
        "rows": int(len(result)),
        "rows_with_complete_causal_c13_history": int(result["goes_history_available"].sum()),
        "observed_rows_with_complete_causal_c13_history": int(valid.sum()),
        "history_frames": history_frames,
        "goes_subdirectory": goes_subdirectory,
        "goes_subdirectory_after": goes_subdirectory_after,
        "goes_transition_utc": goes_transition_utc.isoformat() if goes_transition_utc is not None else None,
        "neighborhood_radius": radius,
        "feature_scale": ("raw values stored in the GOES memmap; normalization_by_year describes "
                          "the transform applied by model dataset loaders, not this diagnostic"),
        "normalization_by_year_and_source": {
            f"{year}/{source}": current.normalization for (year, source), current in cache.items()
        },
        "rows_by_source": {str(name): int(count) for name, count in result["goes_subdirectory_used"].value_counts().items()},
        "available_rows_by_source": {
            str(name): int(count) for name, count in result.loc[result["goes_history_available"], "goes_subdirectory_used"].value_counts().items()
        },
        "spearman_with_b2b_log_residual": correlations,
        "note": "Positive residual means B2b underpredicted in log1p precipitation space.",
        "feature_rows_written": feature_rows,
    }
    return result, summary


def main() -> None:
    args = parse_args()
    if bool(args.goes_subdirectory_after) != bool(args.goes_transition_utc):
        raise ValueError("--goes-subdirectory-after e --goes-transition-utc devem ser informados juntos.")
    transition = pd.to_datetime(args.goes_transition_utc, utc=True, errors="raise") if args.goes_transition_utc else None
    records = pd.read_parquet(args.forecast)
    first_year = int(records["year"].min())
    first = load_goes_year(args.dataset_root, first_year, args.goes_subdirectory)
    pixels, station_ids = load_station_pixels(
        args.mapping, first.frames.shape[1], first.frames.shape[2],
        height_orig=args.mapping_height_orig, width_orig=args.mapping_width_orig,
    )
    annotated, summary = annotate_records(
        records, args.dataset_root, pixels, station_ids, args.history_frames, args.neighborhood_radius,
        args.goes_subdirectory, args.goes_subdirectory_after, transition,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annotated.to_parquet(args.output_dir / "b2b_goes_residual_records.parquet", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(
        "Diagnóstico B2b+GOES concluído | "
        f"linhas_c13_causal={summary['rows_with_complete_causal_c13_history']}/{summary['rows']} | "
        f"saída={args.output_dir}", flush=True,
    )


if __name__ == "__main__":
    main()
