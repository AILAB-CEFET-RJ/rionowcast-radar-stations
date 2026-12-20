"""Causal helpers for the NOAA GOES GLM Level-2 LCFA product."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from nowcasting.goes16 import ensure_utc


GLM_FILENAME = re.compile(
    r"_G(?P<satellite>\d{2})_s(?P<start>\d{13,14})_e(?P<end>\d{13,14})_c\d+\.nc$"
)


def _parse_noaa_time(value: str) -> datetime:
    return datetime.strptime(value[:13], "%Y%j%H%M%S").replace(tzinfo=timezone.utc)


def parse_glm_lcfa_filename(path: str | Path) -> tuple[str, datetime, datetime]:
    """Return spacecraft and acquisition bounds encoded in an LCFA filename."""
    match = GLM_FILENAME.search(Path(path).name)
    if not match or "GLM-L2-LCFA" not in Path(path).name:
        raise ValueError(f"Nome GOES GLM-L2-LCFA inválido: {Path(path).name}")
    start, end = _parse_noaa_time(match.group("start")), _parse_noaa_time(match.group("end"))
    if end < start:
        raise ValueError(f"Nome GOES GLM-L2-LCFA inválido: término anterior ao início em {Path(path).name}")
    return f"GOES-{match.group('satellite')}", start, end


def load_glm_config(path: Path) -> dict[str, Any]:
    """Load the minimal, strict contract used by the GLM coverage audit."""
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"name", "version", "source", "aggregation_windows_minutes", "temporal_alignment"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"{path}: campos obrigatórios ausentes: {sorted(missing)}")
    source = config["source"]
    if source.get("product") != "GLM-L2-LCFA":
        raise ValueError(f"{path}: o produto deve ser GLM-L2-LCFA.")
    if not re.fullmatch(r"GOES-\d{2}", str(source.get("satellite", ""))):
        raise ValueError(f"{path}: source.satellite deve ter formato GOES-16 ou GOES-19.")
    windows = config["aggregation_windows_minutes"]
    if not windows or any(not isinstance(value, int) or value <= 0 for value in windows):
        raise ValueError(f"{path}: aggregation_windows_minutes deve conter inteiros positivos.")
    if sorted(set(windows)) != sorted(windows):
        raise ValueError(f"{path}: aggregation_windows_minutes contém duplicatas ou não está ordenado.")
    if config["temporal_alignment"].get("selection") != "all files ending at or before the radar window start":
        raise ValueError(f"{path}: seleção causal GLM inválida.")
    if float(config["temporal_alignment"].get("maximum_gap_seconds", 0)) < 0:
        raise ValueError(f"{path}: maximum_gap_seconds deve ser não negativo.")
    return config


@dataclass(frozen=True)
class GlmCoverage:
    """Coverage of a strictly past GLM aggregation window."""

    files: tuple[tuple[datetime, datetime, Path], ...]
    requested_seconds: float
    covered_seconds: float
    missing_seconds: float
    causal_errors: int
    newest_end: datetime | None


@dataclass(frozen=True)
class GlmFlashes:
    """Flash-level LCFA observations, with event times represented in UTC seconds."""

    time_seconds: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    energy_joules: np.ndarray
    quality_flag: np.ndarray


def read_glm_lcfa_flashes(path: Path) -> GlmFlashes:
    """Read finite flash observations from a GLM-L2-LCFA NetCDF file.

    The LCFA time offset is decoded using the ``seconds since`` origin carried
    by the source variable. Quality flags are retained: ``0`` means good
    quality, while other valid flags denote documented degradation rather than
    an absent flash.
    """
    try:
        import netCDF4
    except ImportError as error:  # pragma: no cover - dependency checked by CLI
        raise RuntimeError("Leitura GLM requer netCDF4.") from error
    with netCDF4.Dataset(path) as source:
        required = (
            "flash_lat", "flash_lon", "flash_energy", "flash_quality_flag",
            "flash_time_offset_of_last_event",
        )
        missing = [name for name in required if name not in source.variables]
        if missing:
            raise ValueError(f"{path}: variáveis GLM ausentes: {', '.join(missing)}")
        time_variable = source.variables["flash_time_offset_of_last_event"]
        units = str(getattr(time_variable, "units", ""))
        if not units.startswith("seconds since "):
            raise ValueError(f"{path}: unidade temporal GLM inesperada: {units!r}")
        origin = ensure_utc(units.removeprefix("seconds since "))
        offsets = np.ma.asarray(time_variable[:]).filled(np.nan).astype(np.float64)
        latitude = np.ma.asarray(source.variables["flash_lat"][:]).filled(np.nan).astype(np.float64)
        longitude = np.ma.asarray(source.variables["flash_lon"][:]).filled(np.nan).astype(np.float64)
        energy = np.ma.asarray(source.variables["flash_energy"][:]).filled(np.nan).astype(np.float64)
        quality = np.ma.asarray(source.variables["flash_quality_flag"][:]).filled(-1).astype(np.int16)
    valid = np.isfinite(offsets) & np.isfinite(latitude) & np.isfinite(longitude) & np.isfinite(energy) & (quality >= 0)
    return GlmFlashes(
        time_seconds=origin.timestamp() + offsets[valid], latitude=latitude[valid], longitude=longitude[valid],
        energy_joules=energy[valid], quality_flag=quality[valid],
    )


def haversine_km(latitude: np.ndarray, longitude: np.ndarray, reference_latitude: float, reference_longitude: float) -> np.ndarray:
    """Distance from arrays of WGS84 points to one WGS84 reference point."""
    latitude_radians, longitude_radians = np.deg2rad(latitude), np.deg2rad(longitude)
    reference_latitude_radians, reference_longitude_radians = np.deg2rad(reference_latitude), np.deg2rad(reference_longitude)
    a = np.sin((latitude_radians - reference_latitude_radians) / 2.0) ** 2
    a += np.cos(latitude_radians) * np.cos(reference_latitude_radians) * np.sin((longitude_radians - reference_longitude_radians) / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(a))


def local_flash_features(
    flashes: GlmFlashes,
    station_locations: dict[int, tuple[float, float]],
    target: datetime,
    windows_minutes: list[int],
    radius_km: float,
) -> list[dict[str, float | int | str]]:
    """Aggregate causal, station-local flash features for one forecast instant."""
    if radius_km <= 0:
        raise ValueError("radius_km deve ser positivo.")
    target = ensure_utc(target)
    target_seconds = target.timestamp()
    rows: list[dict[str, float | int | str]] = []
    for station_id, (latitude, longitude) in sorted(station_locations.items()):
        local = haversine_km(flashes.latitude, flashes.longitude, latitude, longitude) <= radius_km
        row: dict[str, float | int | str] = {
            "station_id": station_id,
            "timestamp_utc": target.isoformat(),
            "station_latitude": latitude,
            "station_longitude": longitude,
        }
        for window in windows_minutes:
            temporal = (flashes.time_seconds > target_seconds - window * 60.0) & (flashes.time_seconds <= target_seconds)
            selected = local & temporal
            suffix = f"{window}m"
            count = int(selected.sum())
            row[f"flash_count_{suffix}"] = count
            row[f"flash_good_count_{suffix}"] = int((selected & (flashes.quality_flag == 0)).sum())
            row[f"flash_energy_joules_{suffix}"] = float(flashes.energy_joules[selected].sum())
            row[f"flash_age_seconds_{suffix}"] = float(target_seconds - flashes.time_seconds[selected].max()) if count else np.nan
        rows.append(row)
    return rows


def select_causal_glm_files(
    candidates: list[tuple[datetime, datetime, Path]],
    target: datetime,
    window_minutes: int,
    maximum_gap_seconds: float = 0.0,
) -> GlmCoverage:
    """Select LCFA files covering ``(target-window, target]`` without future data.

    Coverage is the union of source acquisition intervals intersected with the
    requested window. A positive gap tolerance accounts for sub-second filename
    rounding but never turns a future file into a valid observation.
    """
    target = ensure_utc(target)
    begin = target - timedelta(minutes=window_minutes)
    selected = sorted(
        ((ensure_utc(start), ensure_utc(end), path) for start, end, path in candidates if end <= target and end > begin),
        key=lambda item: (item[0], item[1], str(item[2])),
    )
    # Candidates come from whole hourly S3 prefixes and naturally include
    # files after ``target``. They are harmless because the predicate above
    # rejects them; causality must be assessed only on retained source files.
    causal_errors = sum(end > target for _, end, _ in selected)
    covered = 0.0
    cursor = begin
    for start, end, _ in selected:
        clipped_start, clipped_end = max(start, begin), min(end, target)
        if clipped_end <= clipped_start:
            continue
        if clipped_start > cursor:
            gap = (clipped_start - cursor).total_seconds()
            if gap > maximum_gap_seconds:
                cursor = clipped_start
        if clipped_end > cursor:
            covered += (clipped_end - cursor).total_seconds()
            cursor = clipped_end
    requested = (target - begin).total_seconds()
    missing = max(0.0, requested - covered)
    return GlmCoverage(
        files=tuple(selected), requested_seconds=requested, covered_seconds=covered,
        missing_seconds=missing, causal_errors=causal_errors,
        newest_end=max((end for _, end, _ in selected), default=None),
    )
