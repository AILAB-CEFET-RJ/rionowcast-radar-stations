"""Select a conservative GOES residual correction for B2b using validation only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import sklearn

from nowcasting.forecast_evaluation import evaluate_records
from nowcasting.goes_residual_calibration import (
    FEATURE_COLUMNS,
    FROZEN_MODEL_SCHEMA_VERSION,
    apply_correction,
    eligible,
    fit_by_horizon,
    freeze_models,
)


def numbers(value: str, *, positive: bool = False) -> list[float]:
    result = [float(part) for part in value.split(",")]
    if not result or any(item <= 0 if positive else item < 0 or item > 1 for item in result):
        raise argparse.ArgumentTypeError("Lista numérica inválida.")
    return result


def record_source(path: Path, frame: pd.DataFrame) -> dict[str, object]:
    """Describe an immutable input candidate without embedding its data."""
    return {"path": str(path), "rows": int(len(frame)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description="B2c: correção residual causal B2b+GOES C13, selecionada na validação.")
    parser.add_argument("--train-records", type=Path, required=True,
                        help="Registros B2b+GOES fora da amostra, estritamente anteriores à validação.")
    parser.add_argument("--validation-records", type=Path, required=True)
    parser.add_argument("--test-records", type=Path, required=True)
    parser.add_argument("--ridge-alphas", type=lambda value: numbers(value, positive=True), default=numbers("0.1,1,10,100", positive=True))
    parser.add_argument("--correction-scales", type=numbers, default=numbers("0,0.25,0.5,1"))
    parser.add_argument("--fixed-ridge-alpha", type=float,
                        help="Alpha previamente selecionado; desativa a busca na validação.")
    parser.add_argument("--fixed-correction-scale", type=float,
                        help="Escala previamente selecionada; desativa a busca na validação.")
    parser.add_argument("--minimum-horizon", type=int, default=4)
    parser.add_argument("--minimum-prediction", type=float, default=1.0)
    parser.add_argument("--thresholds", default="1.25,6.25,12.5")
    parser.add_argument("--experiment-id", default="B2c-B2b-GOES-residual")
    parser.add_argument("--validation-output", type=Path, required=True)
    parser.add_argument("--test-output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--frozen-model-output", type=Path,
                        help="Escreve um artefato JSON inspecionável dos modelos B2c ajustados no OOF.")
    args = parser.parse_args()
    if args.minimum_horizon < 1 or args.minimum_prediction < 0:
        raise ValueError("Os parâmetros do gate devem ser não negativos, com horizonte ao menos um.")
    fixed = (args.fixed_ridge_alpha, args.fixed_correction_scale)
    if (fixed[0] is None) != (fixed[1] is None):
        raise ValueError("Informe --fixed-ridge-alpha e --fixed-correction-scale juntos.")
    if fixed[0] is not None and fixed[0] <= 0:
        raise ValueError("--fixed-ridge-alpha deve ser positivo.")
    if fixed[1] is not None and not 0 <= fixed[1] <= 1:
        raise ValueError("--fixed-correction-scale deve estar em [0, 1].")
    train, validation, test = (pd.read_parquet(path) for path in
                               (args.train_records, args.validation_records, args.test_records))
    candidates = []
    alphas = [fixed[0]] if fixed[0] is not None else args.ridge_alphas
    scales = [fixed[1]] if fixed[1] is not None else args.correction_scales
    for alpha in alphas:
        models = fit_by_horizon(train, alpha=alpha, minimum_horizon=args.minimum_horizon,
                                minimum_prediction=args.minimum_prediction)
        for scale in scales:
            current = apply_correction(validation, models, scale=scale,
                                       minimum_horizon=args.minimum_horizon,
                                       minimum_prediction=args.minimum_prediction, experiment_id=args.experiment_id)
            report = evaluate_records(current, [float(value) for value in args.thresholds.split(",")])
            candidates.append((alpha, scale, models, report))
            print(f"alpha={alpha:g} | escala={scale:g} | val_mae={report['global']['mae']:.6f}", flush=True)
    alpha, scale, models, validation_report = min(candidates, key=lambda item: (item[3]["global"]["mae"], item[1], item[0]))
    validation_output = apply_correction(validation, models, scale=scale, minimum_horizon=args.minimum_horizon,
                                         minimum_prediction=args.minimum_prediction, experiment_id=args.experiment_id)
    test_output = apply_correction(test, models, scale=scale, minimum_horizon=args.minimum_horizon,
                                   minimum_prediction=args.minimum_prediction, experiment_id=args.experiment_id)
    for path, frame in ((args.validation_output, validation_output), (args.test_output, test_output)):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    gate = dict(minimum_horizon=args.minimum_horizon, minimum_prediction=args.minimum_prediction)
    summary = {
        "model": "B2c-causal-gated-B2b-GOES-C13-residual",
        "train_records_must_be_out_of_sample": True,
        "selection_split": "preselected" if fixed[0] is not None else "validation", "report_split": "test",
        "gate": {"minimum_horizon": args.minimum_horizon,
                 "minimum_prediction_mm_15min": args.minimum_prediction},
        "selected_ridge_alpha": alpha, "selected_correction_scale": scale,
        "training_rows_eligible": int(eligible(train, **gate).sum()),
        "validation_rows_eligible": int(eligible(validation, **gate).sum()),
        "test_rows_eligible": int(eligible(test, **gate).sum()),
        "validation_candidates": [{"alpha": item[0], "scale": item[1], "metrics": item[3]} for item in candidates],
        "validation_metrics": validation_report,
        "test_metrics": evaluate_records(test_output, [float(value) for value in args.thresholds.split(",")]),
        "sources": {"train": str(args.train_records), "validation": str(args.validation_records), "test": str(args.test_records)},
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.frozen_model_output:
        artifact = {
            "schema_version": FROZEN_MODEL_SCHEMA_VERSION,
            "model": "B2c-causal-gated-B2b-GOES-C13-residual",
            "status": "frozen-candidate-v1",
            "feature_columns": list(FEATURE_COLUMNS),
            "gate": summary["gate"],
            "correction_scale": scale,
            "ridge_alpha": alpha,
            "models_by_horizon": freeze_models(models),
            "fitted_only_on": record_source(args.train_records, train),
            "validation_report": {"source": record_source(args.validation_records, validation),
                                  "metrics": validation_report},
            "software": {"scikit_learn": sklearn.__version__},
            "selection": "preselected" if fixed[0] is not None else "validation-grid-search",
        }
        args.frozen_model_output.parent.mkdir(parents=True, exist_ok=True)
        args.frozen_model_output.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Artefato B2c congelado | saída={args.frozen_model_output}")
    print(f"B2c exportado | alpha={alpha:g} | escala={scale:g} | saída={args.test_output}")


if __name__ == "__main__":
    main()
