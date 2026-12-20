"""Select B2d nonlinear GOES residual correction on validation only."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from nowcasting.forecast_evaluation import evaluate_records
from nowcasting.goes_residual_calibration import eligible
from nowcasting.goes_residual_nonlinear import apply_correction, fit_by_horizon


def main() -> None:
    p = argparse.ArgumentParser(description="B2d: corretor não linear C13, selecionado somente em 2022.")
    p.add_argument("--train-records", type=Path, required=True); p.add_argument("--validation-records", type=Path, required=True); p.add_argument("--test-records", type=Path, required=True)
    p.add_argument("--minimum-horizon", type=int, default=4); p.add_argument("--minimum-prediction", type=float, default=1.0)
    p.add_argument("--thresholds", default="1.25,6.25,12.5"); p.add_argument("--experiment-id", default="B2d-B2b-GOES-nonlinear")
    p.add_argument("--validation-output", type=Path, required=True); p.add_argument("--test-output", type=Path, required=True); p.add_argument("--summary", type=Path, required=True)
    a = p.parse_args(); thresholds = [float(x) for x in a.thresholds.split(",")]
    train, val, test = (pd.read_parquet(x) for x in (a.train_records, a.validation_records, a.test_records))
    candidates = []
    for leaves in (3, 7):
        for l2 in (0.1, 1.0):
            models = fit_by_horizon(train, max_leaf_nodes=leaves, l2_regularization=l2, minimum_horizon=a.minimum_horizon, minimum_prediction=a.minimum_prediction)
            for scale in (0.0, 0.5, 1.0):
                output = apply_correction(val, models, scale=scale, minimum_horizon=a.minimum_horizon, minimum_prediction=a.minimum_prediction, experiment_id=a.experiment_id)
                report = evaluate_records(output, thresholds)
                candidates.append((leaves, l2, scale, models, report))
                print(f"leaves={leaves} | l2={l2:g} | escala={scale:g} | val_mae={report['global']['mae']:.6f}", flush=True)
    leaves, l2, scale, models, validation = min(candidates, key=lambda x: (x[4]["global"]["mae"], x[0], -x[1], x[2]))
    outputs = [(a.validation_output, apply_correction(val, models, scale=scale, minimum_horizon=a.minimum_horizon, minimum_prediction=a.minimum_prediction, experiment_id=a.experiment_id)), (a.test_output, apply_correction(test, models, scale=scale, minimum_horizon=a.minimum_horizon, minimum_prediction=a.minimum_prediction, experiment_id=a.experiment_id))]
    for path, frame in outputs: path.parent.mkdir(parents=True, exist_ok=True); frame.to_parquet(path, index=False)
    gate = dict(minimum_horizon=a.minimum_horizon, minimum_prediction=a.minimum_prediction)
    summary = {"model":"B2d-low-capacity-HistGradientBoosting-GOES-residual", "selection_split":"validation", "report_split":"test", "gate":gate, "selected":{"max_leaf_nodes":leaves,"l2_regularization":l2,"correction_scale":scale}, "validation_candidates":[{"max_leaf_nodes":x[0],"l2_regularization":x[1],"correction_scale":x[2],"metrics":x[4]} for x in candidates], "validation_metrics":validation, "test_metrics":evaluate_records(outputs[1][1], thresholds), "rows_eligible":{"train":int(eligible(train,**gate).sum()),"validation":int(eligible(val,**gate).sum()),"test":int(eligible(test,**gate).sum())}, "sources":{"train":str(a.train_records),"validation":str(a.validation_records),"test":str(a.test_records)}}
    a.summary.parent.mkdir(parents=True, exist_ok=True); a.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(f"B2d exportado | leaves={leaves} | l2={l2:g} | escala={scale:g} | saída={a.test_output}")
if __name__ == "__main__": main()
