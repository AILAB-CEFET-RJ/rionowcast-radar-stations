"""Create one target-free B2b forecast record file from causal operational inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nowcasting.b2b_inference import b2b_records, load_frozen_b2b, predict_b2b
from nowcasting.goes_c13_features import load_station_pixels


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Produz B2b causal de uma janela para shadow mode, sem alvos futuros.")
    parser.add_argument("--frames-rgb", type=Path, required=True, help="NPY uint8 [5, H, W, 3], encerrado em --input-timestamp.")
    parser.add_argument("--station-history", type=Path, required=True,
                        help="NPZ com arrays log1p [5, estações], mask [5, estações] e station_ids.")
    parser.add_argument("--input-timestamp", required=True, help="Fim UTC da última janela de entrada.")
    parser.add_argument("--ridge-readouts", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--mapping-height-orig", type=int, default=654)
    parser.add_argument("--mapping-width-orig", type=int, default=656)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--experiment-id", default="B2b-v1-shadow")
    args = parser.parse_args()
    timestamp = pd.to_datetime(args.input_timestamp, utc=True, errors="raise")
    models, configuration = load_frozen_b2b(args.ridge_readouts, args.configuration)
    frames = np.load(args.frames_rgb, allow_pickle=False)
    with np.load(args.station_history, allow_pickle=False) as history:
        required = {"log1p", "mask", "station_ids"}
        if missing := required - set(history.files):
            raise ValueError(f"--station-history: arrays ausentes: {sorted(missing)}")
        values, masks, input_ids = history["log1p"], history["mask"], history["station_ids"].astype(int).tolist()
    pixels, mapped_ids = load_station_pixels(args.mapping, frames.shape[1], frames.shape[2],
                                             height_orig=args.mapping_height_orig, width_orig=args.mapping_width_orig)
    if input_ids != mapped_ids or configuration.get("station_ids") != mapped_ids:
        raise ValueError("A ordem das estações do histórico, mapeamento e artefato B2b deve ser idêntica.")
    prediction, fallback, missing_history = predict_b2b(
        frames, values, masks, pixels, models, optical_weight=float(configuration["fixed_blend_weight"]),
        radius=int(configuration["neighborhood_radius"]),
    )
    records = b2b_records(prediction, mapped_ids, timestamp, experiment_id=args.experiment_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records.to_parquet(args.output, index=False)
    summary = {"operation": "B2b-one-window-shadow", "target_accessed": False,
               "input_timestamp": timestamp.isoformat(), "forecast_rows": int(len(records)),
               "flow_fallback": bool(fallback), "stations_without_history": int(missing_history),
               "fixed_parameters": {"ridge_alpha": configuration["fixed_ridge_alpha"],
                                    "optical_flow_weight": configuration["fixed_blend_weight"]},
               "sources": {name: {"path": str(path), "sha256": digest(path)} for name, path in
                           {"frames_rgb": args.frames_rgb, "station_history": args.station_history,
                            "ridge_readouts": args.ridge_readouts, "configuration": args.configuration}.items()}}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"B2b shadow concluído | linhas={len(records)} | fallback_fluxo={fallback} | saída={args.output}")


if __name__ == "__main__":
    main()
