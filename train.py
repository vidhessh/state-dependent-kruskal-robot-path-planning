#!/usr/bin/env python3
"""
train.py -- Adaptive Kruskal coefficient model training.

Trains one HistGradientBoostingRegressor per coefficient (alpha, beta,
gamma, delta, epsilon, zeta) to predict the Pareto-selected Adaptive
Kruskal coefficients from live simulator state features.

Data source: adaptive_training_dataset_pareto.csv (genuine Pareto-selected
state-level dataset produced by datagen.py against warehouse2.py). No
synthetic data, no label perturbation, no re-normalization of the
ground-truth labels -- only of the model's own predictions at inference
time, as specified.
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
SEED = 42
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(WORK_DIR, "adaptive_training_dataset_pareto.csv")
MODEL_DIR = os.path.join(WORK_DIR, "adaptive_model")
os.makedirs(MODEL_DIR, exist_ok=True)

EXPECTED_FEATURE_COLUMNS = [
    "scenario_type", "bot_row", "bot_col", "target_row", "target_col",
    "distance_to_target_cells", "distance_to_target_m",
    "moving_robot_count", "cong_scale", "congestion_mean_current",
    "congestion_max_current", "congestion_min_current",
    "route_mean_clearance_current", "route_min_clearance_current",
]
TARGET_COLUMNS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    report_lines = []

    def log(line=""):
        print(line)
        report_lines.append(line)

    # --------------------------------------------------------------
    # 1. LOAD + VERIFY
    # --------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)

    missing_cols = [c for c in EXPECTED_FEATURE_COLUMNS + TARGET_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    check_cols = EXPECTED_FEATURE_COLUMNS + TARGET_COLUMNS
    numeric_check_df = df[check_cols].apply(pd.to_numeric, errors="coerce") \
        if False else df[check_cols]  # scenario_type is non-numeric; handle separately below

    # NaN check across all required columns (scenario_type included, as categorical NaN check)
    nan_count = int(df[check_cols].isna().sum().sum())
    # Inf check only applies to numeric columns
    numeric_cols_for_inf = [c for c in check_cols if c != "scenario_type"]
    inf_count = int(np.isinf(df[numeric_cols_for_inf].values).sum())

    if nan_count > 0:
        raise ValueError(f"Found {nan_count} NaN values in required feature/target columns.")
    if inf_count > 0:
        raise ValueError(f"Found {inf_count} infinite values in required numeric columns.")

    # Coefficient sum check
    coeff_sums = df[TARGET_COLUMNS].sum(axis=1)
    bad_sums = df[~np.isclose(coeff_sums, 1.0, atol=1e-4)]
    if len(bad_sums) > 0:
        raise ValueError(f"{len(bad_sums)} rows have coefficient sums that are not ~1.0")

    log("=" * 60)
    log("DATASET INSPECTION")
    log("=" * 60)
    log(f"Dataset shape: {df.shape}")
    log(f"Unique scenarios: {df['scenario_id'].nunique()}")
    log(f"NaN values found: {nan_count}")
    log(f"Infinite values found: {inf_count}")
    log(f"Coefficient sum range: [{coeff_sums.min():.10f}, {coeff_sums.max():.10f}]")

    log("\nCoefficient statistics (ground-truth, Pareto-selected):")
    coeff_stats = df[TARGET_COLUMNS].describe().T[["mean", "std", "min", "max"]]
    log(coeff_stats.to_string())

    # --------------------------------------------------------------
    # 2. CONSTANT-FEATURE CHECK
    # --------------------------------------------------------------
    log("\n" + "=" * 60)
    log("CONSTANT FEATURE CHECK")
    log("=" * 60)
    constant_features = []
    for c in EXPECTED_FEATURE_COLUMNS:
        nun = df[c].nunique()
        if nun <= 1:
            constant_features.append(c)
            log(f"CONSTANT: '{c}' has only one unique value: {df[c].unique().tolist()}")
        else:
            log(f"variable: '{c}' has {nun} unique values")

    feature_columns = [c for c in EXPECTED_FEATURE_COLUMNS if c not in constant_features]
    if constant_features:
        log(f"\nRemoved constant feature(s) from model input: {constant_features}")
        log("(Documented removal -- these provide zero variance and no predictive signal.)")

    log(f"\nFinal feature list used for modeling ({len(feature_columns)} features):")
    log(str(feature_columns))

    # --------------------------------------------------------------
    # 3. SCENARIO-LEVEL SPLIT
    # --------------------------------------------------------------
    scenario_ids = sorted(df["scenario_id"].unique().tolist())

    train_ids, temp_ids = train_test_split(
        scenario_ids, test_size=(1.0 - TRAIN_FRAC), random_state=SEED
    )
    val_relative = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=(1.0 - val_relative), random_state=SEED
    )

    train_ids_set, val_ids_set, test_ids_set = set(train_ids), set(val_ids), set(test_ids)

    overlap_train_val = train_ids_set & val_ids_set
    overlap_train_test = train_ids_set & test_ids_set
    overlap_val_test = val_ids_set & test_ids_set

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise RuntimeError(
            f"Scenario leakage detected! "
            f"train∩val={overlap_train_val}, train∩test={overlap_train_test}, "
            f"val∩test={overlap_val_test}"
        )
    leakage_check = "PASSED"

    train_df = df[df["scenario_id"].isin(train_ids_set)].reset_index(drop=True)
    val_df = df[df["scenario_id"].isin(val_ids_set)].reset_index(drop=True)
    test_df = df[df["scenario_id"].isin(test_ids_set)].reset_index(drop=True)

    log("\n" + "=" * 60)
    log("SCENARIO-LEVEL SPLIT")
    log("=" * 60)
    log(f"Total scenarios: {len(scenario_ids)}")
    log(f"Training scenarios: {len(train_ids)} ({len(train_df)} rows)")
    log(f"Validation scenarios: {len(val_ids)} ({len(val_df)} rows)")
    log(f"Test scenarios: {len(test_ids)} ({len(test_df)} rows)")
    log(f"train ∩ val: {overlap_train_val if overlap_train_val else 'empty'}")
    log(f"train ∩ test: {overlap_train_test if overlap_train_test else 'empty'}")
    log(f"val ∩ test: {overlap_val_test if overlap_val_test else 'empty'}")
    log(f"Scenario leakage check: {leakage_check}")

    # --------------------------------------------------------------
    # 4. PREPROCESSING
    # --------------------------------------------------------------
    # All remaining features are numeric (scenario_type was constant and
    # dropped above), so preprocessing is a passthrough ColumnTransformer.
    # Kept as an explicit fitted object so warehouse2.py can load and
    # apply it consistently at inference time.
    preprocessor = ColumnTransformer(
        transformers=[("num", "passthrough", feature_columns)]
    )

    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]
    X_test = test_df[feature_columns]

    preprocessor.fit(X_train)
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    # --------------------------------------------------------------
    # 5. TRAIN ONE MODEL PER COEFFICIENT
    # --------------------------------------------------------------
    models = {}
    for target in TARGET_COLUMNS:
        model = HistGradientBoostingRegressor(random_state=SEED)
        model.fit(X_train_t, train_df[target].values)
        models[target] = model

    # --------------------------------------------------------------
    # 6. PREDICTIONS (RAW + NORMALIZED)
    # --------------------------------------------------------------
    def predict_matrix(X_t):
        preds = np.column_stack([models[t].predict(X_t) for t in TARGET_COLUMNS])
        return preds

    def normalize_matrix(preds):
        clipped = np.clip(preds, 0.0, None)
        row_sums = clipped.sum(axis=1, keepdims=True)
        safe_sums = np.where(row_sums == 0, 1.0, row_sums)
        normalized = clipped / safe_sums
        return normalized

    raw_preds = {
        "train": predict_matrix(X_train_t),
        "val": predict_matrix(X_val_t),
        "test": predict_matrix(X_test_t),
    }
    norm_preds = {split: normalize_matrix(p) for split, p in raw_preds.items()}

    true_vals = {
        "train": train_df[TARGET_COLUMNS].values,
        "val": val_df[TARGET_COLUMNS].values,
        "test": test_df[TARGET_COLUMNS].values,
    }

    # --------------------------------------------------------------
    # 7. METRICS
    # --------------------------------------------------------------
    def overall_metrics(y_true, y_pred):
        return {
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": rmse(y_true, y_pred),
        }

    def per_coeff_metrics(y_true, y_pred):
        out = {}
        for i, t in enumerate(TARGET_COLUMNS):
            out[t] = {
                "MAE": float(mean_absolute_error(y_true[:, i], y_pred[:, i])),
                "RMSE": rmse(y_true[:, i], y_pred[:, i]),
            }
        return out

    results_raw = {split: overall_metrics(true_vals[split], raw_preds[split]) for split in ["train", "val", "test"]}
    results_norm = {split: overall_metrics(true_vals[split], norm_preds[split]) for split in ["train", "val", "test"]}
    per_coeff_raw = {split: per_coeff_metrics(true_vals[split], raw_preds[split]) for split in ["train", "val", "test"]}
    per_coeff_norm = {split: per_coeff_metrics(true_vals[split], norm_preds[split]) for split in ["train", "val", "test"]}

    # Normalized sum check (across all splits combined)
    all_norm_preds = np.vstack([norm_preds["train"], norm_preds["val"], norm_preds["test"]])
    all_norm_sums = all_norm_preds.sum(axis=1)
    sum_min = float(all_norm_sums.min())
    sum_max = float(all_norm_sums.max())
    sum_mean = float(all_norm_sums.mean())

    log("\n" + "=" * 60)
    log("MODEL")
    log("=" * 60)
    log("Model: HistGradientBoostingRegressor (one per coefficient)")
    log("Preprocessing: ColumnTransformer (passthrough, numeric features only)")
    log(f"Random seed: {SEED}")

    log("\n" + "=" * 60)
    log("EVALUATION -- RAW PREDICTIONS")
    log("=" * 60)
    for split in ["train", "val", "test"]:
        log(f"\n[{split.upper()}] Overall -- MAE: {results_raw[split]['MAE']:.6f}  RMSE: {results_raw[split]['RMSE']:.6f}")
        for t in TARGET_COLUMNS:
            m = per_coeff_raw[split][t]
            log(f"  {t:8s} MAE: {m['MAE']:.6f}  RMSE: {m['RMSE']:.6f}")

    log("\n" + "=" * 60)
    log("EVALUATION -- NORMALIZED PREDICTIONS (clip negatives, sum-to-1)")
    log("=" * 60)
    for split in ["train", "val", "test"]:
        log(f"\n[{split.upper()}] Overall -- MAE: {results_norm[split]['MAE']:.6f}  RMSE: {results_norm[split]['RMSE']:.6f}")
        for t in TARGET_COLUMNS:
            m = per_coeff_norm[split][t]
            log(f"  {t:8s} MAE: {m['MAE']:.6f}  RMSE: {m['RMSE']:.6f}")

    log("\n" + "=" * 60)
    log("NORMALIZED PREDICTION SUM CHECK (all splits combined)")
    log("=" * 60)
    log(f"Coefficient sum min:  {sum_min:.10f}")
    log(f"Coefficient sum max:  {sum_max:.10f}")
    log(f"Coefficient sum mean: {sum_mean:.10f}")

    # --------------------------------------------------------------
    # 8. SAVE MODEL BUNDLE + SPLIT DATASETS
    # --------------------------------------------------------------
    model_path = os.path.join(MODEL_DIR, "adaptive_hist_gradient_boosting_model.joblib")
    preproc_path = os.path.join(MODEL_DIR, "adaptive_preprocessor.joblib")
    bundle_path = os.path.join(MODEL_DIR, "adaptive_kruskal_model_bundle.joblib")
    info_path = os.path.join(MODEL_DIR, "training_info.json")

    joblib.dump(models, model_path)
    joblib.dump(preprocessor, preproc_path)

    bundle = {
        "models": models,
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "expected_feature_columns_original": EXPECTED_FEATURE_COLUMNS,
        "dropped_constant_features": constant_features,
        "target_columns": TARGET_COLUMNS,
        "random_seed": SEED,
        "model_type": "HistGradientBoostingRegressor",
        "postprocessing": "clip negative to 0, then normalize to sum to 1",
        "train_scenario_ids": sorted(train_ids),
        "val_scenario_ids": sorted(val_ids),
        "test_scenario_ids": sorted(test_ids),
        "source_dataset": os.path.basename(DATA_PATH),
    }
    joblib.dump(bundle, bundle_path)

    train_df.to_csv(os.path.join(MODEL_DIR, "train_pareto.csv"), index=False)
    val_df.to_csv(os.path.join(MODEL_DIR, "validation_pareto.csv"), index=False)
    test_df.to_csv(os.path.join(MODEL_DIR, "test_pareto.csv"), index=False)

    training_info = {
        "source_dataset": os.path.basename(DATA_PATH),
        "dataset_shape": list(df.shape),
        "total_scenarios": int(df["scenario_id"].nunique()),
        "feature_columns": feature_columns,
        "expected_feature_columns_original": EXPECTED_FEATURE_COLUMNS,
        "dropped_constant_features": constant_features,
        "target_columns": TARGET_COLUMNS,
        "random_seed": SEED,
        "model_type": "HistGradientBoostingRegressor",
        "preprocessing": "ColumnTransformer passthrough (numeric only)",
        "split": {
            "train_scenarios": len(train_ids),
            "val_scenarios": len(val_ids),
            "test_scenarios": len(test_ids),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "leakage_check": leakage_check,
        },
        "metrics_raw": results_raw,
        "metrics_raw_per_coefficient": per_coeff_raw,
        "metrics_normalized": results_norm,
        "metrics_normalized_per_coefficient": per_coeff_norm,
        "normalized_sum_check": {"min": sum_min, "max": sum_max, "mean": sum_mean},
        "postprocessing": "clip negative to 0, then normalize to sum to 1",
        "model_files": {
            "model": os.path.basename(model_path),
            "preprocessor": os.path.basename(preproc_path),
            "bundle": os.path.basename(bundle_path),
        },
    }
    with open(info_path, "w") as f:
        json.dump(training_info, f, indent=2)

    log("\n" + "=" * 60)
    log("MODEL SAVED SUCCESSFULLY")
    log("=" * 60)
    log(f"Model dir: {MODEL_DIR}")
    log(f"  {os.path.basename(model_path)}")
    log(f"  {os.path.basename(preproc_path)}")
    log(f"  {os.path.basename(bundle_path)}")
    log(f"  {os.path.basename(info_path)}")
    log(f"  train_pareto.csv ({len(train_df)} rows)")
    log(f"  validation_pareto.csv ({len(val_df)} rows)")
    log(f"  test_pareto.csv ({len(test_df)} rows)")

    # --------------------------------------------------------------
    # 9. FINAL THESIS-STYLE REPORT
    # --------------------------------------------------------------
    final = []
    final.append("=" * 60)
    final.append("ADAPTIVE KRUSKAL MODEL TRAINING")
    final.append("=" * 60)
    final.append("")
    final.append("DATASET")
    final.append(f"Dataset file: {os.path.basename(DATA_PATH)}")
    final.append(f"Total rows: {df.shape[0]}")
    final.append(f"Total scenarios: {df['scenario_id'].nunique()}")
    final.append(f"Features: {feature_columns}")
    final.append(f"Targets: {TARGET_COLUMNS}")
    final.append("")
    final.append("TARGET COEFFICIENT STATISTICS")
    final.append(coeff_stats.to_string())
    final.append("")
    final.append("SCENARIO-LEVEL SPLIT")
    final.append(f"Training scenarios: {len(train_ids)}")
    final.append(f"Validation scenarios: {len(val_ids)}")
    final.append(f"Test scenarios: {len(test_ids)}")
    final.append(f"Training rows: {len(train_df)}")
    final.append(f"Validation rows: {len(val_df)}")
    final.append(f"Test rows: {len(test_df)}")
    final.append(f"Scenario leakage check: {leakage_check}")
    final.append("")
    final.append("MODEL")
    final.append("Model: HistGradientBoostingRegressor (one per coefficient)")
    final.append("Preprocessing: ColumnTransformer passthrough (numeric only)")
    final.append(f"Random seed: {SEED}")
    final.append("")
    final.append("TRAINING RESULTS (normalized predictions)")
    final.append(f"MAE: {results_norm['train']['MAE']:.6f}")
    final.append(f"RMSE: {results_norm['train']['RMSE']:.6f}")
    final.append("")
    final.append("VALIDATION RESULTS (normalized predictions)")
    final.append(f"MAE: {results_norm['val']['MAE']:.6f}")
    final.append(f"RMSE: {results_norm['val']['RMSE']:.6f}")
    final.append("")
    final.append("TEST RESULTS (normalized predictions)")
    final.append(f"MAE: {results_norm['test']['MAE']:.6f}")
    final.append(f"RMSE: {results_norm['test']['RMSE']:.6f}")
    final.append("")
    final.append("PER-COEFFICIENT TEST PERFORMANCE (normalized predictions)")
    for t in TARGET_COLUMNS:
        m = per_coeff_norm["test"][t]
        final.append(f"{t}: MAE={m['MAE']:.6f}  RMSE={m['RMSE']:.6f}")
    final.append("")
    final.append("NORMALIZED PREDICTION CHECK")
    final.append(f"Coefficient sum min: {sum_min:.10f}")
    final.append(f"Coefficient sum max: {sum_max:.10f}")
    final.append(f"Coefficient sum mean: {sum_mean:.10f}")
    final.append("")
    final.append("MODEL SAVED SUCCESSFULLY")
    final.append(f"Directory: {MODEL_DIR}")
    final.append("=" * 60)

    print("\n" + "\n".join(final))
    with open(os.path.join(MODEL_DIR, "training_report.txt"), "w") as f:
        f.write("\n".join(report_lines) + "\n\n" + "\n".join(final))


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"\nTotal training script runtime: {time.perf_counter() - t0:.2f}s")