"""Audit causal coverage of public GOES GLM-L2-LCFA files for radar times."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from nowcasting.glm import load_glm_config, parse_glm_lcfa_filename, select_causal_glm_files
from nowcasting.goes16 import ensure_utc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita cobertura causal do produto GOES GLM-L2-LCFA.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--glm-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--year-start", type=int, required=True)
    parser.add_argument("--year-end", type=int, required=True)
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--sample-every", type=int, default=1,
                        help="Auditar um a cada N timestamps de radar; padrão: todos.")
    return parser.parse_args()


def config_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hour_prefix(config: dict, timestamp) -> str:
    timestamp = ensure_utc(timestamp)
    source = config["source"]
    return f"{source['bucket']}/{source['product']}/{timestamp.year}/{timestamp.timetuple().tm_yday:03d}/{timestamp.hour:02d}"


def candidates_near(filesystem, config: dict, target, lookback_minutes: int, cache: dict[str, list[tuple]]) -> list[tuple]:
    """List the only S3 hour prefixes that may overlap a trailing GLM window."""
    target = ensure_utc(target)
    anchor = (target - timedelta(minutes=lookback_minutes)).replace(minute=0, second=0, microsecond=0)
    last = target.replace(minute=0, second=0, microsecond=0)
    candidates: list[tuple] = []
    while anchor <= last:
        prefix = hour_prefix(config, anchor)
        if prefix not in cache:
            try:
                objects = filesystem.ls(prefix, detail=False)
            except FileNotFoundError:
                objects = []
            except Exception as error:
                raise RuntimeError(f"Falha ao listar {prefix}: {error}") from error
            entries: list[tuple] = []
            for remote in objects:
                try:
                    satellite, start, end = parse_glm_lcfa_filename(remote)
                except ValueError:
                    continue
                if satellite == config["source"]["satellite"]:
                    entries.append((start, end, Path(remote)))
            cache[prefix] = entries
        candidates.extend(cache[prefix])
        anchor += timedelta(hours=1)
    return candidates


def timestamp_in_scope(timestamp, start: date | None, end: date | None) -> bool:
    day = ensure_utc(timestamp).date()
    return (start is None or day >= start) and (end is None or day <= end)


def audit_year(filesystem, config: dict, dataset_root: Path, year: int, start_date: date | None, end_date: date | None, sample_every: int) -> list[dict]:
    timestamps = np.load(dataset_root / f"year={year}" / "radar_timestamps.npy", allow_pickle=False)
    selected = [ensure_utc(value) for index, value in enumerate(timestamps) if index % sample_every == 0 and timestamp_in_scope(value, start_date, end_date)]
    cache: dict[str, list[tuple]] = {}
    windows = config["aggregation_windows_minutes"]
    max_window = max(windows)
    rows: list[dict] = []
    for index, timestamp in enumerate(selected, start=1):
        candidates = candidates_near(filesystem, config, timestamp, max_window, cache)
        for window in windows:
            coverage = select_causal_glm_files(
                candidates, timestamp, window,
                maximum_gap_seconds=float(config["temporal_alignment"]["maximum_gap_seconds"]),
            )
            newest_age = "" if coverage.newest_end is None else (timestamp - coverage.newest_end).total_seconds()
            rows.append({
                "year": year,
                "timestamp_utc": timestamp.isoformat(),
                "window_minutes": window,
                "source_files": len(coverage.files),
                "requested_seconds": coverage.requested_seconds,
                "covered_seconds": coverage.covered_seconds,
                "missing_seconds": coverage.missing_seconds,
                "complete": int(coverage.missing_seconds <= float(config["temporal_alignment"]["maximum_gap_seconds"])),
                "newest_source_age_seconds": newest_age,
                "causality_errors": coverage.causal_errors,
            })
        if index % 100 == 0 or index == len(selected):
            print(f"[{year}] timestamps auditados={index}/{len(selected)} | prefixes em cache={len(cache)}", flush=True)
    return rows


def main() -> None:
    args = parse_args()
    if args.year_end < args.year_start or args.sample_every < 1:
        raise ValueError("Intervalo de anos ou --sample-every inválido.")
    if (args.start_date is None) != (args.end_date is None) or (args.start_date and args.end_date < args.start_date):
        raise ValueError("Informe --start-date e --end-date juntos, em ordem crescente.")
    try:
        import s3fs
    except ImportError as error:
        raise RuntimeError("Auditoria GLM requer s3fs; instale requirements.txt.") from error
    config = load_glm_config(args.glm_config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filesystem = s3fs.S3FileSystem(anon=True)
    rows: list[dict] = []
    for year in range(args.year_start, args.year_end + 1):
        rows.extend(audit_year(filesystem, config, args.dataset_root, year, args.start_date, args.end_date, args.sample_every))
    fields = ("year", "timestamp_utc", "window_minutes", "source_files", "requested_seconds", "covered_seconds", "missing_seconds", "complete", "newest_source_age_seconds", "causality_errors")
    with (args.output_dir / "coverage.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for window in config["aggregation_windows_minutes"]:
        subset = [row for row in rows if row["window_minutes"] == window]
        complete = sum(row["complete"] for row in subset)
        summaries.append({
            "window_minutes": window,
            "timestamps": len(subset),
            "complete_timestamps": complete,
            "complete_fraction": complete / len(subset) if subset else 0.0,
            "causality_errors": sum(row["causality_errors"] for row in subset),
        })
    summary = {
        "glm_config": str(args.glm_config),
        "glm_config_sha256": config_digest(args.glm_config),
        "dataset_root": str(args.dataset_root),
        "years": [args.year_start, args.year_end],
        "scope": {"start_date": args.start_date.isoformat() if args.start_date else None, "end_date": args.end_date.isoformat() if args.end_date else None},
        "sample_every": args.sample_every,
        "windows": summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Auditoria GLM concluída | timestamps={len(rows) // len(config['aggregation_windows_minutes'])} | saída={args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
