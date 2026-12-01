"""Validate and concatenate temporally out-of-fold B2b+GOES records for B2c."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from nowcasting.forecast_evaluation import KEY_COLUMNS, validate_records


REQUIRED_GOES_COLUMNS = {
    "goes_history_available", "c13_last_mean", "c13_last_min", "c13_history_mean", "c13_delta", "c13_trend",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Concatena registros B2b+GOES fora da amostra para treinar B2c sem cruzar a validação."
    )
    parser.add_argument("--inputs", type=Path, nargs="+", required=True,
                        help="Parquets anotados por origem temporal; cada arquivo deve conter anos distintos.")
    parser.add_argument("--maximum-year", type=int, default=2021,
                        help="Maior ano autorizado no treino; padrão preserva 2022 para seleção.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    if not args.inputs:
        raise ValueError("Informe ao menos um Parquet de origem temporal.")
    frames, seen_years = [], set()
    for path in args.inputs:
        frame = pd.read_parquet(path)
        missing = REQUIRED_GOES_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: não é um registro B2b+GOES completo; faltam {sorted(missing)}.")
        validated = validate_records(frame, str(path))
        years = {int(year) for year in validated["year"].unique()}
        if not years:
            raise ValueError(f"{path}: não contém registros.")
        if max(years) > args.maximum_year:
            raise ValueError(f"{path}: inclui {sorted(years)} acima de --maximum-year={args.maximum_year}.")
        if seen_years & years:
            raise ValueError(f"{path}: anos repetidos entre origens temporais: {sorted(seen_years & years)}.")
        seen_years.update(years)
        # Retain diagnostic columns after canonical-record validation.
        frames.append(frame.copy())
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("A concatenação contém chaves duplicadas de previsão.")
    result = result.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    observed = result["is_observed"].astype(bool)
    summary = {
        "scope": "B2c out-of-fold training records only",
        "inputs": [str(path) for path in args.inputs],
        "years": sorted(seen_years),
        "maximum_year": args.maximum_year,
        "rows": int(len(result)),
        "observed_rows": int(observed.sum()),
        "goes_complete_rows": int(result["goes_history_available"].astype(bool).sum()),
        "output": str(args.output),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"OOF B2c preparado | anos={summary['years']} | linhas={summary['rows']} | saída={args.output}")


if __name__ == "__main__":
    main()
