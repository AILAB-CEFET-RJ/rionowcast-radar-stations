#!/usr/bin/env python3
"""Exploratory distribution-shift analysis for paired forecast records.

This script deliberately does not select a model or tune a hyperparameter.  It
compares a validation period with a held-out period that has already been
opened, so its output must be reported as post-hoc exploratory evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["year", "target_timestamp", "horizon", "station_id"]
INTENSITIES = (("weak", 0.0, 1.25), ("moderate", 1.25, 6.25),
               ("strong", 6.25, 12.5), ("extreme", 12.5, np.inf))


def named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NOME=ARQUIVO.parquet.")
    name, path = value.split("=", 1)
    return name, Path(path)


def valid_records(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    required = {*KEYS, "predicted_mm_15min", "observed_mm_15min", "is_observed", "radar_echo_fraction"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: colunas ausentes: {sorted(missing)}")
    frame = frame.loc[frame["is_observed"], list(required)].copy()
    frame["target_timestamp"] = pd.to_datetime(frame["target_timestamp"], utc=True, errors="raise")
    local = frame["target_timestamp"].dt.tz_convert("America/Sao_Paulo")
    frame["local_day"] = local.dt.date.astype(str)
    frame["month"] = local.dt.month.astype(int)
    return frame.sort_values(KEYS).reset_index(drop=True)


def echo_edges(validation: pd.DataFrame) -> np.ndarray:
    # Fixed from validation only: zero plus the non-zero 50th, 90th and 99th percentiles.
    nonzero = validation.loc[validation["radar_echo_fraction"] > 0, "radar_echo_fraction"]
    edges = np.unique(np.r_[0.0, np.quantile(nonzero, (0.5, 0.9, 0.99)), np.inf])
    if len(edges) < 3:
        raise ValueError("A validação não possui variação suficiente de eco para formar estratos.")
    return edges


def add_strata(frame: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    result = frame.copy()
    result["intensity"] = pd.cut(result["observed_mm_15min"],
                                  bins=[-np.inf, 1.25, 6.25, 12.5, np.inf],
                                  labels=[item[0] for item in INTENSITIES], right=False).astype(str)
    result["echo_bin"] = pd.cut(result["radar_echo_fraction"], bins=edges,
                                 include_lowest=True, right=True).astype(str)
    return result


def metrics(frame: pd.DataFrame, prediction: str, weights: np.ndarray | None = None) -> dict[str, float]:
    error = frame[prediction].to_numpy(float) - frame["observed_mm_15min"].to_numpy(float)
    weight = np.ones(len(frame), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    total = float(weight.sum())
    return {"n": int(len(frame)), "effective_weight": total,
            "mae": float(np.sum(weight * np.abs(error)) / total),
            "rmse": float(np.sqrt(np.sum(weight * error ** 2) / total)),
            "bias": float(np.sum(weight * error) / total)}


def distribution_rows(frame: pd.DataFrame, period: str) -> list[dict]:
    observed, echo = frame["observed_mm_15min"].to_numpy(), frame["radar_echo_fraction"].to_numpy()
    positive = observed[observed > 0]
    rows = [{"period": period, "variable": "overview", "level": "all", "n": len(frame),
             "share": 1.0, "mean_observed_mm": float(observed.mean()), "mean_echo": float(echo.mean())}]
    for name, low, high in INTENSITIES:
        rows.append({"period": period, "variable": "intensity", "level": name, "n": int(((observed >= low) & (observed < high)).sum()),
                     "share": float(((observed >= low) & (observed < high)).mean())})
    for quantile in (0.95, 0.99, 0.999):
        rows.append({"period": period, "variable": "positive_quantile", "level": str(quantile), "n": len(positive),
                     "value": float(np.quantile(positive, quantile))})
        rows.append({"period": period, "variable": "echo_quantile", "level": str(quantile), "n": len(echo),
                     "value": float(np.quantile(echo, quantile))})
    for month, group in frame.groupby("month", sort=True):
        rows.append({"period": period, "variable": "month", "level": str(month), "n": len(group), "share": len(group) / len(frame)})
    return rows


def psi(reference: pd.Series, current: pd.Series) -> float:
    levels = reference.index.union(current.index)
    p, q = reference.reindex(levels, fill_value=0).to_numpy(float), current.reindex(levels, fill_value=0).to_numpy(float)
    epsilon = 1e-8
    return float(np.sum((p - q) * np.log((p + epsilon) / (q + epsilon))))


def weights_to_validation(validation: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    columns = ["month", "horizon", "station_id", "echo_bin"]
    reference = validation.groupby(columns, observed=True).size().rename("reference_n")
    current = test.groupby(columns, observed=True).size().rename("test_n")
    table = pd.concat([reference, current], axis=1).fillna(0).reset_index()
    table["reference_share"] = table.reference_n / table.reference_n.sum()
    table["test_share"] = table.test_n / table.test_n.sum()
    table["weight"] = np.where(table.test_n > 0, table.reference_share / table.test_share, np.nan)
    merged = test.merge(table[columns + ["weight"]], on=columns, how="left", validate="many_to_one")
    if merged.weight.isna().any():
        raise ValueError("Há estratos da validação sem cobertura no teste; não é possível padronizar.")
    return merged.weight.to_numpy(float), table


def paired_effects(baseline: pd.DataFrame, candidate: pd.DataFrame, label: str, period: str) -> list[dict]:
    right = candidate[KEYS + ["predicted_mm_15min"]].rename(columns={"predicted_mm_15min": "candidate_prediction"})
    frame = baseline.merge(right, on=KEYS, validate="one_to_one")
    frame["baseline_prediction"] = frame["predicted_mm_15min"]
    scopes = [("global", "all", frame)]
    for column in ("year", "month", "horizon", "intensity", "echo_bin"):
        scopes.extend((column, str(value), group) for value, group in frame.groupby(column, observed=True, sort=True))
    rows = []
    for scope, level, group in scopes:
        base, cand = metrics(group, "baseline_prediction"), metrics(group, "candidate_prediction")
        rows.append({"period": period, "comparison": label, "scope": scope, "level": level, "n": base["n"],
                     "mae_delta_a1_minus_baseline": cand["mae"] - base["mae"],
                     "rmse_delta_a1_minus_baseline": cand["rmse"] - base["rmse"],
                     "bias_delta_a1_minus_baseline": cand["bias"] - base["bias"]})
    return rows


def bootstrap_standardized(baseline: pd.DataFrame, candidate: pd.DataFrame, weights: np.ndarray, replicates: int, seed: int) -> dict:
    frame = baseline[KEYS + ["local_day", "observed_mm_15min", "predicted_mm_15min"]].copy()
    frame["candidate"] = candidate["predicted_mm_15min"].to_numpy()
    frame["weight"] = weights
    frame["base_error"] = frame.predicted_mm_15min - frame.observed_mm_15min
    frame["candidate_error"] = frame.candidate - frame.observed_mm_15min
    daily = frame.groupby("local_day").apply(lambda g: pd.Series({
        "w": g.weight.sum(), "base_ae": (g.weight * g.base_error.abs()).sum(), "candidate_ae": (g.weight * g.candidate_error.abs()).sum(),
        "base_se": (g.weight * g.base_error ** 2).sum(), "candidate_se": (g.weight * g.candidate_error ** 2).sum(),
    }), include_groups=False).to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(daily), size=(replicates, len(daily)))
    totals = daily[draws].sum(axis=1)
    base_mae, cand_mae = totals[:, 1] / totals[:, 0], totals[:, 2] / totals[:, 0]
    base_rmse, cand_rmse = np.sqrt(totals[:, 3] / totals[:, 0]), np.sqrt(totals[:, 4] / totals[:, 0])
    return {"mae_delta": float(np.mean(cand_mae - base_mae)), "mae_ci95": np.quantile(cand_mae - base_mae, (.025, .975)).tolist(),
            "rmse_delta": float(np.mean(cand_rmse - base_rmse)), "rmse_ci95": np.quantile(cand_rmse - base_rmse, (.025, .975)).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Análise exploratória de shift entre validação e teste.")
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--baseline", action="append", type=named_path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261129)
    args = parser.parse_args()
    validation, test = valid_records(args.validation), valid_records(args.test)
    candidate = valid_records(args.candidate)
    if not test[KEYS].equals(candidate[KEYS]):
        raise ValueError("Candidate e teste de referência não têm as mesmas chaves.")
    edges = echo_edges(validation)
    validation, test, candidate = (add_strata(frame, edges) for frame in (validation, test, candidate))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    distributions = distribution_rows(validation, "validation_2022") + distribution_rows(test, "test_2023_2024")
    pd.DataFrame(distributions).to_csv(args.output_dir / "distribution_summary.csv", index=False)
    shifts = []
    for column in ("month", "intensity", "echo_bin"):
        shifts.append({"variable": column, "psi_validation_to_test": psi(validation[column].value_counts(normalize=True), test[column].value_counts(normalize=True))})
    pd.DataFrame(shifts).to_csv(args.output_dir / "distribution_shift.csv", index=False)
    weight, weight_table = weights_to_validation(validation, test)
    weight_table.to_csv(args.output_dir / "standardization_weights.csv", index=False)
    effects, standardized = [], []
    for offset, (name, path) in enumerate(args.baseline):
        baseline = add_strata(valid_records(path), edges)
        if not test[KEYS].equals(baseline[KEYS]):
            raise ValueError(f"{name}: chaves diferentes do teste.")
        effects.extend(paired_effects(baseline, candidate, name, "test_2023_2024"))
        base_metrics, candidate_metrics = metrics(baseline, "predicted_mm_15min", weight), metrics(candidate, "predicted_mm_15min", weight)
        boot = bootstrap_standardized(baseline, candidate, weight, args.bootstrap_replicates, args.bootstrap_seed + offset)
        standardized.append({"comparison": name, "n": base_metrics["n"], "effective_weight": base_metrics["effective_weight"],
                             "mae_delta_a1_minus_baseline": candidate_metrics["mae"] - base_metrics["mae"],
                             "rmse_delta_a1_minus_baseline": candidate_metrics["rmse"] - base_metrics["rmse"], **boot})
    pd.DataFrame(effects).to_csv(args.output_dir / "stratified_effects.csv", index=False)
    pd.DataFrame(standardized).to_csv(args.output_dir / "standardized_effects.csv", index=False)
    summary = {"status": "exploratory_post_test", "echo_bin_edges": edges.tolist(), "weighting_covariates": ["month", "horizon", "station_id", "echo_bin"],
               "bootstrap": {"replicates": args.bootstrap_replicates, "unit": "local day in America/Sao_Paulo"},
               "outputs": ["distribution_summary.csv", "distribution_shift.csv", "standardization_weights.csv", "stratified_effects.csv", "standardized_effects.csv"]}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Análise salva em {args.output_dir}")


if __name__ == "__main__":
    main()
