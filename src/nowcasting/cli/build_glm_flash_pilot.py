"""Build a small, causal station-local GLM flash-feature pilot."""
from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from nowcasting.cli.audit_glm_lcfa import candidates_near
from nowcasting.glm import (
    local_flash_features,
    load_glm_config,
    read_glm_lcfa_flashes,
    select_causal_glm_files,
)
from nowcasting.goes16 import ensure_utc, target_grid_latlon
from nowcasting.radar_capture import load_capture_config


def utc_datetime(value: str) -> datetime:
    parsed = ensure_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
    if parsed.isoformat() != value.replace("Z", "+00:00") and not value.endswith("Z"):
        # Naive timestamps are silently made UTC by ensure_utc, which is not
        # acceptable for a contract supplied at the command line.
        if datetime.fromisoformat(value).tzinfo is None:
            raise argparse.ArgumentTypeError("Timestamp deve declarar UTC, por exemplo 2022-04-01T00:00:00+00:00.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gera atributos locais e causais de flashes GLM para um piloto curto.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--glm-config", type=Path, required=True)
    parser.add_argument("--radar-config", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--start-utc", type=utc_datetime, required=True)
    parser.add_argument("--end-utc", type=utc_datetime, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--neighborhood-radius-km", type=float, default=20.0)
    return parser.parse_args()


def station_locations(root: Path, latitude_grid: np.ndarray, longitude_grid: np.ndarray) -> dict[int, tuple[float, float]]:
    """Recover stable station cells from sparse targets, then locate their centres."""
    with np.load(root / "targets_alertario_sparse.npz", allow_pickle=False) as source:
        identifiers, rows, columns = source["station_id"], source["row"], source["column"]
    locations: dict[int, tuple[float, float]] = {}
    for identifier, row, column in zip(identifiers, rows, columns, strict=True):
        station_id = int(identifier)
        location = (float(latitude_grid[int(row), int(column)]), float(longitude_grid[int(row), int(column)]))
        previous = locations.setdefault(station_id, location)
        if previous != location:
            raise ValueError(f"Estação {station_id} possui células inconsistentes no target esparso.")
    return locations


def observed_targets(root: Path, frames: set[int]) -> dict[int, dict[int, float]]:
    with np.load(root / "targets_alertario_sparse.npz", allow_pickle=False) as source:
        sparse_frames, identifiers, values = source["frame"], source["station_id"], source["value"]
    selected = np.isin(sparse_frames, np.fromiter(frames, dtype=np.int32))
    result: dict[int, dict[int, float]] = {}
    for frame, identifier, value in zip(sparse_frames[selected], identifiers[selected], values[selected], strict=True):
        result.setdefault(int(frame), {})[int(identifier)] = float(np.expm1(value))
    return result


def main() -> None:
    args = parse_args()
    if args.end_utc < args.start_utc or args.neighborhood_radius_km <= 0:
        raise ValueError("Intervalo temporal ou raio de vizinhança inválido.")
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} já existe; escolha outro destino para preservar o piloto.")
    try:
        import pandas as pd
        import s3fs
    except ImportError as error:
        raise RuntimeError("Piloto GLM requer pandas, pyarrow, s3fs e netCDF4.") from error
    config = load_glm_config(args.glm_config)
    windows = list(config["aggregation_windows_minutes"])
    root = args.dataset_root / f"year={args.year}"
    raw_timestamps = np.load(root / "radar_timestamps.npy", allow_pickle=False)
    timestamps = [ensure_utc(value) for value in raw_timestamps]
    selected = [(index, timestamp) for index, timestamp in enumerate(timestamps) if args.start_utc <= timestamp <= args.end_utc]
    if not selected:
        raise ValueError("Nenhum timestamp de radar no intervalo solicitado.")
    radar_config = load_capture_config(args.radar_config)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    height, width = tuple(metadata["shape"])[1:3]
    latitude_grid, longitude_grid = target_grid_latlon(radar_config, height, width)
    locations = station_locations(root, latitude_grid, longitude_grid)
    target_by_frame = observed_targets(root, {index for index, _ in selected})
    filesystem = s3fs.S3FileSystem(anon=True)
    listing_cache: dict[str, list[tuple]] = {}
    flash_cache = {}
    rows: list[dict] = []
    source_manifest: list[dict] = []
    max_window = max(windows)
    with tempfile.TemporaryDirectory(prefix="rionowcast-glm-") as temporary_directory:
        temporary_root = Path(temporary_directory)
        for ordinal, (frame, timestamp) in enumerate(selected, start=1):
            candidates = candidates_near(filesystem, config, timestamp, max_window, listing_cache)
            coverage = select_causal_glm_files(
                candidates, timestamp, max_window,
                maximum_gap_seconds=float(config["temporal_alignment"]["maximum_gap_seconds"]),
            )
            if coverage.missing_seconds > float(config["temporal_alignment"]["maximum_gap_seconds"]) or coverage.causal_errors:
                raise RuntimeError(f"{timestamp.isoformat()}: cobertura GLM causal incompleta para {max_window} min.")
            selected_flashes = []
            for start, end, remote in coverage.files:
                remote_text = str(remote)
                if remote_text not in flash_cache:
                    local = temporary_root / Path(remote_text).name
                    try:
                        filesystem.get(remote_text, str(local))
                        flash_cache[remote_text] = read_glm_lcfa_flashes(local)
                    finally:
                        local.unlink(missing_ok=True)
                selected_flashes.append(flash_cache[remote_text])
                source_manifest.append({
                    "radar_frame": frame, "radar_timestamp_utc": timestamp.isoformat(),
                    "source_start_utc": start.isoformat(), "source_end_utc": end.isoformat(), "remote": remote_text,
                })
            flashes = type(selected_flashes[0])(
                time_seconds=np.concatenate([item.time_seconds for item in selected_flashes]),
                latitude=np.concatenate([item.latitude for item in selected_flashes]),
                longitude=np.concatenate([item.longitude for item in selected_flashes]),
                energy_joules=np.concatenate([item.energy_joules for item in selected_flashes]),
                quality_flag=np.concatenate([item.quality_flag for item in selected_flashes]),
            )
            frame_rows = local_flash_features(flashes, locations, timestamp, windows, args.neighborhood_radius_km)
            for row in frame_rows:
                observed = target_by_frame.get(frame, {}).get(int(row["station_id"]))
                row["radar_frame"] = frame
                row["observed_mm15"] = observed if observed is not None else np.nan
                row["observed_available"] = int(observed is not None)
            rows.extend(frame_rows)
            print(f"[{ordinal}/{len(selected)}] {timestamp.isoformat()} | fontes={len(coverage.files)} | flashes únicos={len(flashes.time_seconds)}", flush=True)
    args.output_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(args.output_dir / "features.parquet", index=False)
    with (args.output_dir / "source_manifest.jsonl").open("w", encoding="utf-8") as file:
        for row in source_manifest:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    output_metadata = {
        "purpose": "P1 GLM flash-feature causal pilot; not a trained forecast model",
        "year": args.year,
        "start_utc": args.start_utc.isoformat(),
        "end_utc": args.end_utc.isoformat(),
        "timestamps": len(selected),
        "station_count": len(locations),
        "rows": len(rows),
        "neighborhood_radius_km": args.neighborhood_radius_km,
        "windows_minutes": windows,
        "target": "observed mm/15min aligned to radar frame; diagnostic only",
        "glm_config": str(args.glm_config),
        "source_files_unique": len(flash_cache),
        "source_timestamp_semantics": "LCFA acquisition end UTC; each file ends at or before radar timestamp",
        "features_file": "features.parquet",
        "source_manifest_file": "source_manifest.jsonl",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(output_metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Piloto GLM concluído | linhas={len(rows)} | fontes únicas={len(flash_cache)} | saída={args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
