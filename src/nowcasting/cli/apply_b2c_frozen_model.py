"""Apply a pre-frozen B2c GOES correction without calibration or target access."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from nowcasting.goes_residual_calibration import apply_correction, eligible, load_frozen_model


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aplica um B2c congelado a registros B2b+GOES, sem ajustar parâmetros ou consultar alvos."
    )
    parser.add_argument("--model", type=Path, required=True, help="Artefato B2c-v1 JSON.")
    parser.add_argument("--input-records", type=Path, required=True, help="Parquet B2b já enriquecido com C13 causal.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--experiment-id", default="B2c-v1-frozen")
    args = parser.parse_args()
    if args.input_records.resolve() == args.output.resolve():
        raise ValueError("A saída B2c não pode sobrescrever os registros B2b de entrada.")

    artifact, models = load_frozen_model(args.model)
    records = pd.read_parquet(args.input_records)
    gate = artifact["gate"]
    minimum_horizon = int(gate["minimum_horizon"])
    minimum_prediction = float(gate["minimum_prediction_mm_15min"])
    operational_gate = eligible(records, minimum_horizon=minimum_horizon,
                                minimum_prediction=minimum_prediction)
    horizons = records["horizon"].to_numpy(int)
    modeled = operational_gate & pd.Series(horizons).isin(models).to_numpy()
    corrected = apply_correction(
        records, models, scale=float(artifact["correction_scale"]),
        minimum_horizon=minimum_horizon, minimum_prediction=minimum_prediction,
        experiment_id=args.experiment_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    corrected.to_parquet(args.output, index=False)
    summary = {
        "operation": "apply-frozen-b2c",
        "calibration_performed": False,
        "model": {"path": str(args.model), "sha256": sha256(args.model),
                  "schema_version": artifact["schema_version"], "status": artifact.get("status")},
        "input": {"path": str(args.input_records), "sha256": sha256(args.input_records), "rows": int(len(records))},
        "output": {"path": str(args.output), "rows": int(len(corrected))},
        "experiment_id": args.experiment_id,
        "gate": gate,
        "correction_scale": artifact["correction_scale"],
        "rows_gate_eligible": int(operational_gate.sum()),
        "rows_correctable": int(modeled.sum()),
        "rows_unchanged": int(len(records) - modeled.sum()),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"B2c congelado aplicado | corrigíveis={summary['rows_correctable']}/{len(records)} | saída={args.output}")


if __name__ == "__main__":
    main()
