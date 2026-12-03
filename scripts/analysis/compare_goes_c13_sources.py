#!/usr/bin/env python3
"""Compare co-temporal, reprojected C13 fields from two GOES sources.

This audit is descriptive. It establishes neither precipitation skill nor a
license to combine sources in a trained model; it tests whether a fixed C13
normalization is plausible at the GOES-16/GOES-19 handoff.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara C13 co-temporal de duas fontes GOES reprojetadas.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--left-subdirectory", required=True)
    parser.add_argument("--right-subdirectory", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-values-per-frame", type=int, default=16384,
                        help="Amostra espacial máxima por frame para quantis globais; 16384 usa toda a grade 128x128.")
    return parser.parse_args()


def load_source(year_dir: Path, subdirectory: str) -> tuple[dict, np.memmap, np.ndarray]:
    source_dir = year_dir / subdirectory
    metadata = json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("channels") != ["C13"]:
        raise ValueError(f"{source_dir}: a comparação requer somente C13.")
    shape = tuple(metadata["shape"])
    if len(shape) != 4 or shape[-1] != 1:
        raise ValueError(f"{source_dir}: shape C13 inválido: {shape}.")
    frames = np.memmap(source_dir / metadata["frames_file"], dtype=np.dtype(metadata["dtype"]), mode="r", shape=shape)
    available = np.load(source_dir / metadata["availability_file"], allow_pickle=False).astype(bool)
    if len(available) != shape[0]:
        raise ValueError(f"{source_dir}: disponibilidade incompatível com shape.")
    return metadata, frames, available


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {str(q): float(np.quantile(values, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)}


def compare(left: np.ndarray, right: np.ndarray, indexes: np.ndarray, max_values_per_frame: int) -> tuple[dict, pd.DataFrame]:
    if max_values_per_frame < 1:
        raise ValueError("--max-values-per-frame deve ser positivo.")
    samples_left, samples_right, rows = [], [], []
    height, width = left.shape[1:3]
    flat_size = height * width
    take = min(flat_size, max_values_per_frame)
    sample_indexes = np.linspace(0, flat_size - 1, take, dtype=np.int64)
    for frame in indexes:
        a = np.asarray(left[frame, :, :, 0], dtype=np.float64).reshape(-1)[sample_indexes]
        b = np.asarray(right[frame, :, :, 0], dtype=np.float64).reshape(-1)[sample_indexes]
        finite = np.isfinite(a) & np.isfinite(b)
        if not finite.any():
            continue
        a, b = a[finite], b[finite]
        difference = b - a
        correlation = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) and np.std(b) else np.nan
        rows.append({"frame": int(frame), "pixels": int(len(a)), "left_mean": float(a.mean()),
                     "right_mean": float(b.mean()), "difference_right_minus_left_mean": float(difference.mean()),
                     "difference_right_minus_left_mae": float(np.abs(difference).mean()),
                     "difference_right_minus_left_rmse": float(np.sqrt(np.square(difference).mean())),
                     "spatial_correlation": correlation})
        samples_left.append(a)
        samples_right.append(b)
    if not samples_left:
        raise ValueError("Não há pixels finitos co-temporais para comparar.")
    a, b = np.concatenate(samples_left), np.concatenate(samples_right)
    difference = b - a
    summary = {"pixels": int(len(a)), "left": {"mean": float(a.mean()), "std": float(a.std()), "quantiles": quantiles(a)},
               "right": {"mean": float(b.mean()), "std": float(b.std()), "quantiles": quantiles(b)},
               "difference_right_minus_left": {"mean": float(difference.mean()), "mae": float(np.abs(difference).mean()),
                                                  "rmse": float(np.sqrt(np.square(difference).mean())), "quantiles": quantiles(difference)},
               "pixelwise_correlation": float(np.corrcoef(a, b)[0, 1])}
    return summary, pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    year_dir = args.dataset_root / f"year={args.year}"
    left_metadata, left, left_available = load_source(year_dir, args.left_subdirectory)
    right_metadata, right, right_available = load_source(year_dir, args.right_subdirectory)
    if left.shape != right.shape:
        raise ValueError(f"Shapes divergentes: {left.shape} versus {right.shape}.")
    if left_metadata.get("target_grid") != right_metadata.get("target_grid"):
        raise ValueError("Grades-alvo divergentes; comparação pixel a pixel não é válida.")
    timestamps = np.load(year_dir / "radar_timestamps.npy", allow_pickle=False)
    indexes = np.flatnonzero(left_available & right_available)
    summary, per_frame = compare(left, right, indexes, args.max_values_per_frame)
    result = {"scope": "co-temporal descriptive source-compatibility audit; not precipitation-skill evaluation",
              "year": args.year, "left": {"subdirectory": args.left_subdirectory, "satellite": left_metadata.get("source_satellite"), "normalization": left_metadata.get("normalization")},
              "right": {"subdirectory": args.right_subdirectory, "satellite": right_metadata.get("source_satellite"), "normalization": right_metadata.get("normalization")},
              "target_grid_equal": True, "co_temporal_frames": int(len(indexes)),
              "first_timestamp_utc": str(timestamps[indexes[0]]) if len(indexes) else None,
              "last_timestamp_utc": str(timestamps[indexes[-1]]) if len(indexes) else None,
              "comparison": summary}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_frame.to_csv(args.output_dir / "per_frame.csv", index=False)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Comparação C13 concluída | frames={len(indexes)} | pixels={summary['pixels']} | saída={args.output_dir}")


if __name__ == "__main__":
    main()
