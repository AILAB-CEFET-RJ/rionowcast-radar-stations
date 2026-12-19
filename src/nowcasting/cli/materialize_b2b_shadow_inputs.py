"""Materialize one audited, causal B2b input window from PNGs and AlertaRio."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from nowcasting.goes_c13_features import load_station_pixels
from nowcasting.operational_inference import aggregate_capture_bucket
from nowcasting.operational_shadow_inputs import input_timestamps, station_history
from nowcasting.radar_capture import load_capture_config, parse_capture_timestamp
from nowcasting.radar_timestamps import local_filename_timestamp_to_utc


def main() -> None:
    parser = argparse.ArgumentParser(description="Materializa cinco entradas B2b causalmente auditadas, sem alvos futuros.")
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--capture-config", type=Path, required=True)
    parser.add_argument("--alertario-root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--input-end-utc", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-height", type=int, default=128)
    parser.add_argument("--frame-width", type=int, default=128)
    parser.add_argument("--history-frames", type=int, default=5)
    parser.add_argument("--aggregate-minutes", type=int, default=15)
    parser.add_argument("--min-frames-per-bucket", type=int, default=6)
    parser.add_argument("--mapping-height-orig", type=int, default=654)
    parser.add_argument("--mapping-width-orig", type=int, default=656)
    parser.add_argument("--max-m15", type=float, default=175.0)
    args = parser.parse_args()
    if min(args.frame_height, args.frame_width, args.history_frames, args.aggregate_minutes, args.min_frames_per_bucket) <= 0:
        raise ValueError("Dimensões, história, agregação e mínimo de frames devem ser positivos.")
    end = pd.to_datetime(args.input_end_utc, utc=True, errors="raise")
    timestamps = input_timestamps(end, args.history_frames, args.aggregate_minutes)
    capture_config = load_capture_config(args.capture_config)
    source_timezone = capture_config.get("temporal_alignment", {}).get("png_filename_timezone")
    if not source_timezone:
        raise ValueError("capture-config sem temporal_alignment.png_filename_timezone.")
    wanted = set(timestamps)
    buckets: dict[pd.Timestamp, list[Path]] = defaultdict(list)
    invalid_names = 0
    for path in args.capture_root.rglob("*.png"):
        try:
            captured = pd.Timestamp(local_filename_timestamp_to_utc(parse_capture_timestamp(path), source_timezone))
        except (TypeError, ValueError):
            invalid_names += 1
            continue
        bucket = captured.floor(f"{args.aggregate_minutes}min")
        if bucket in wanted:
            buckets[bucket].append(path)
    missing_buckets = [timestamp.isoformat() for timestamp in timestamps if len(buckets[timestamp]) < args.min_frames_per_bucket]
    if missing_buckets:
        raise ValueError(f"Cobertura de radar insuficiente nas janelas: {missing_buckets}")
    frames = np.stack([aggregate_capture_bucket(sorted(buckets[timestamp]), capture_config, args.frame_width, args.frame_height)
                       for timestamp in timestamps])
    _, station_ids = load_station_pixels(args.mapping, args.frame_height, args.frame_width,
                                         height_orig=args.mapping_height_orig, width_orig=args.mapping_width_orig)
    observations = []
    # m15 timestamps end the accumulation; -15 min maps them to radar-window starts.
    offset = pd.Timedelta(minutes=-args.aggregate_minutes)
    observation_times = set(timestamps - offset)
    for path in sorted(args.alertario_root.rglob("*.parquet")):
        frame = pd.read_parquet(path, columns=["estacao_id", "dia_utc", "m15"])
        frame["timestamp"] = pd.to_datetime(frame["dia_utc"], utc=True, errors="coerce").dt.floor(f"{args.aggregate_minutes}min")
        frame["m15"] = pd.to_numeric(frame["m15"], errors="coerce")
        frame = frame.loc[frame["timestamp"].isin(observation_times) & frame["estacao_id"].isin(station_ids) &
                          frame["m15"].ge(0) & frame["m15"].le(args.max_m15), ["estacao_id", "timestamp", "m15"]]
        if not frame.empty:
            observations.append(frame)
    raw = pd.concat(observations, ignore_index=True) if observations else pd.DataFrame(columns=["estacao_id", "timestamp", "m15"])
    raw = raw.groupby(["estacao_id", "timestamp"], as_index=False)["m15"].max()
    raw = raw.rename(columns={"estacao_id": "station_id"})
    raw["radar_timestamp"] = raw["timestamp"] + offset
    values, masks = station_history(raw, station_ids, timestamps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "frames_rgb.npy", frames)
    np.savez_compressed(args.output_dir / "station_history.npz", log1p=values, mask=masks, station_ids=np.asarray(station_ids))
    (args.output_dir / "input_timestamp.txt").write_text(end.isoformat() + "\n", encoding="utf-8")
    summary = {"operation": "materialize-B2b-shadow-inputs", "target_accessed": False,
               "input_timestamps_utc": [timestamp.isoformat() for timestamp in timestamps],
               "radar": {"frames_per_bucket": {timestamp.isoformat(): len(buckets[timestamp]) for timestamp in timestamps},
                         "invalid_png_names_ignored": invalid_names, "shape": list(frames.shape)},
               "stations": {"count": len(station_ids), "observed_history_cells": int(masks.sum()),
                            "total_history_cells": int(masks.size), "m15_to_radar_offset_minutes": -args.aggregate_minutes},
               "outputs": {"frames_rgb": "frames_rgb.npy", "station_history": "station_history.npz"}}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Entradas B2b materializadas | buckets={len(timestamps)} | estações_observadas={int(masks.sum())}/{masks.size} | saída={args.output_dir}")


if __name__ == "__main__":
    main()
