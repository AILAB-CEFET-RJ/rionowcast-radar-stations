"""Produce B2c-v1 shadow forecasts from B2b records and causal GOES C13."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from nowcasting.goes_c13_features import annotate_causal_c13, load_goes_year, load_station_pixels
from nowcasting.goes_residual_calibration import apply_correction, eligible, load_frozen_model


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shadow pipeline B2b -> C13 causal -> B2c congelado; não lê alvos nem recalibra."
    )
    parser.add_argument("--b2b-records", type=Path, required=True,
                        help="Previsões B2b canônicas, inclusive sem observed_mm_15min/is_observed.")
    parser.add_argument("--model", type=Path, required=True, help="Artefato B2c-v1 JSON congelado.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--mapping-height-orig", type=int, default=654)
    parser.add_argument("--mapping-width-orig", type=int, default=656)
    parser.add_argument("--history-frames", type=int, default=5)
    parser.add_argument("--neighborhood-radius", type=int, default=2)
    parser.add_argument("--goes-subdirectory", default="goes19")
    parser.add_argument("--goes-subdirectory-after")
    parser.add_argument("--goes-transition-utc")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", default="B2c-v1-shadow")
    args = parser.parse_args()
    if bool(args.goes_subdirectory_after) != bool(args.goes_transition_utc):
        raise ValueError("--goes-subdirectory-after e --goes-transition-utc devem ser informados juntos.")
    if min(args.history_frames, args.neighborhood_radius + 1) <= 0:
        raise ValueError("--history-frames deve ser positivo e --neighborhood-radius não negativo.")
    records = pd.read_parquet(args.b2b_records)
    if records.empty:
        raise ValueError("--b2b-records não contém previsões.")
    first_year = int(records["year"].min())
    first = load_goes_year(args.dataset_root, first_year, args.goes_subdirectory)
    pixels, station_ids = load_station_pixels(args.mapping, first.frames.shape[1], first.frames.shape[2],
                                              height_orig=args.mapping_height_orig, width_orig=args.mapping_width_orig)
    transition = pd.to_datetime(args.goes_transition_utc, utc=True, errors="raise") if args.goes_transition_utc else None
    annotated, enrichment = annotate_causal_c13(
        records, args.dataset_root, pixels, station_ids, history_frames=args.history_frames,
        radius=args.neighborhood_radius, goes_subdirectory=args.goes_subdirectory,
        goes_subdirectory_after=args.goes_subdirectory_after, goes_transition_utc=transition,
    )
    artifact, models = load_frozen_model(args.model)
    gate = artifact["gate"]
    operational_gate = eligible(annotated, minimum_horizon=int(gate["minimum_horizon"]),
                                minimum_prediction=float(gate["minimum_prediction_mm_15min"]))
    horizons = annotated["horizon"].to_numpy(int)
    modeled = operational_gate & pd.Series(horizons).isin(models).to_numpy()
    corrected = apply_correction(
        annotated, models, scale=float(artifact["correction_scale"]),
        minimum_horizon=int(gate["minimum_horizon"]),
        minimum_prediction=float(gate["minimum_prediction_mm_15min"]), experiment_id=args.experiment_id,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annotated.to_parquet(args.output_dir / "b2b_goes_causal.parquet", index=False)
    corrected.to_parquet(args.output_dir / "B2c.parquet", index=False)
    summary = {
        "operation": "B2b-to-B2c-frozen-shadow", "calibration_performed": False,
        "input_b2b": {"path": str(args.b2b_records), "sha256": digest(args.b2b_records), "rows": int(len(records))},
        "model": {"path": str(args.model), "sha256": digest(args.model), "status": artifact.get("status")},
        "enrichment": enrichment, "gate": gate, "correction_scale": artifact["correction_scale"],
        "rows_gate_eligible": int(operational_gate.sum()), "rows_corrected": int(modeled.sum()),
        "outputs": {"causal_b2b_goes": "b2b_goes_causal.parquet", "b2c": "B2c.parquet"},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Shadow B2c concluído | corrigidas={summary['rows_corrected']}/{len(records)} | saída={args.output_dir}")


if __name__ == "__main__":
    main()
