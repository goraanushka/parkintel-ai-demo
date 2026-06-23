
"""
utils/ml_model.py
=================
ParkIntel AI 2.0 ML backend.

Must-have upgrades:
1. XGBoost for future illegal-parking hotspot prediction.
2. SHAP explainability for model drivers.
3. H3 geospatial indexing for road-area cells.
4. Repeat-offender / repeat-pattern scoring.

Accuracy statement:
Metrics measure future illegal-parking hotspot prediction using time-based
validation. They do not measure live traffic-congestion accuracy.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    import h3  # type: ignore
    H3_AVAILABLE = True
except Exception:
    h3 = None
    H3_AVAILABLE = False

try:
    import shap  # type: ignore
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

try:
    from xgboost import XGBClassifier  # type: ignore
    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils.scoring import add_row_scores


OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "parkintel_xgboost_hotspot_model.pkl")
METRICS_PATH = os.path.join(OUTPUT_DIR, "model_metrics.json")
PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, "predicted_hotspots.csv")
SHAP_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "shap_summary.csv")
REPEAT_OFFENDER_PATH = os.path.join(OUTPUT_DIR, "repeat_offender_scores.csv")


@dataclass
class ModelResult:
    model_name: str
    model: Any
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    feature_table: pd.DataFrame
    target_threshold: float
    split_period: str
    shap_summary: pd.DataFrame
    repeat_scores: pd.DataFrame


def _h3_cell(lat: float, lon: float, resolution: int) -> str:
    if pd.isna(lat) or pd.isna(lon):
        return "UNKNOWN"
    if H3_AVAILABLE:
        try:
            if hasattr(h3, "latlng_to_cell"):
                return str(h3.latlng_to_cell(float(lat), float(lon), int(resolution)))
            if hasattr(h3, "geo_to_h3"):
                return str(h3.geo_to_h3(float(lat), float(lon), int(resolution)))
        except Exception:
            pass
    # Fallback lets code run even before h3 install; requirements installs real h3.
    scale = max(1000, int(10 ** max(3, min(int(resolution) - 4, 5))))
    return f"fallback_h3_{int(round(float(lat) * scale))}_{int(round(float(lon) * scale))}"


def _h3_center(cell: str, fallback_lat: float, fallback_lon: float) -> tuple[float, float]:
    if H3_AVAILABLE and not str(cell).startswith("fallback_h3_"):
        try:
            if hasattr(h3, "cell_to_latlng"):
                lat, lon = h3.cell_to_latlng(cell)
                return float(lat), float(lon)
            if hasattr(h3, "h3_to_geo"):
                lat, lon = h3.h3_to_geo(cell)
                return float(lat), float(lon)
        except Exception:
            pass
    return float(fallback_lat), float(fallback_lon)


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0, np.nan)).fillna(0)


def _top_value_by_group(df: pd.DataFrame, group_cols: list[str], value_col: str) -> pd.DataFrame:
    tmp = df[group_cols + [value_col]].copy()
    tmp[value_col] = tmp[value_col].fillna("UNKNOWN").astype(str)
    counts = tmp.groupby(group_cols + [value_col], observed=True).size().reset_index(name="_n")
    counts = counts.sort_values(group_cols + ["_n"], ascending=[True] * len(group_cols) + [False])
    return counts.drop_duplicates(group_cols)[group_cols + [value_col]]


def _top_numeric_by_group(df: pd.DataFrame, group_cols: list[str], value_col: str) -> pd.DataFrame:
    tmp = df[group_cols + [value_col]].dropna().copy()
    tmp[value_col] = tmp[value_col].astype(int)
    counts = tmp.groupby(group_cols + [value_col], observed=True).size().reset_index(name="_n")
    counts = counts.sort_values(group_cols + ["_n"], ascending=[True] * len(group_cols) + [False])
    return counts.drop_duplicates(group_cols)[group_cols + [value_col]]


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float | None:
    if len(y_true) == 0:
        return None
    k = min(k, len(y_true))
    if k <= 0:
        return None
    order = np.argsort(y_score)[::-1][:k]
    return float(np.mean(y_true[order]))


def _positive_scores(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        return 1 / (1 + np.exp(-raw))
    return model.predict(X).astype(float)


def _best_threshold_for_accuracy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.50
    best_thr, best_acc = 0.50, -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        acc = accuracy_score(y_true, (y_score >= thr).astype(int))
        if acc > best_acc:
            best_thr, best_acc = float(thr), float(acc)
    return best_thr


def _repeat_key_columns(work: pd.DataFrame) -> list[str]:
    candidates = [
        "vehicle_number", "vehicle_no", "registration_number", "reg_no",
        "vehicle_id", "offender_id", "owner_id", "plate", "license_plate",
        "vehicle_registration_no", "rc_number",
    ]
    found = [c for c in candidates if c in work.columns]
    if found:
        return found[:1]
    return ["police_station", "location", "vehicle_type", "violation_type_primary"]


def build_repeat_offender_scores(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for col in ["police_station", "location", "vehicle_type", "violation_type_primary"]:
        if col not in work.columns:
            work[col] = "UNKNOWN"
        work[col] = work[col].fillna("UNKNOWN").astype(str)
    work["created_datetime"] = pd.to_datetime(work.get("created_datetime"), errors="coerce", utc=True)

    key_cols = _repeat_key_columns(work)
    work["_repeat_key"] = work[key_cols].astype(str).agg(" | ".join, axis=1)
    work = work.sort_values(["_repeat_key", "created_datetime"]).reset_index(drop=True)
    work["prior_repeat_count"] = work.groupby("_repeat_key").cumcount()
    work["repeat_offender_score"] = np.log1p(work["prior_repeat_count"]) * 100

    out = (
        work.groupby("_repeat_key", observed=True)
        .agg(
            repeat_count=("_repeat_key", "size"),
            first_seen=("created_datetime", "min"),
            last_seen=("created_datetime", "max"),
            police_station=("police_station", "first"),
            location=("location", "first"),
            vehicle_type=("vehicle_type", "first"),
            violation_type_primary=("violation_type_primary", "first"),
            repeat_offender_score=("repeat_offender_score", "max"),
        )
        .reset_index()
        .sort_values(["repeat_count", "repeat_offender_score"], ascending=False)
    )
    out.insert(0, "rank", range(1, len(out) + 1))
    out["scoring_mode"] = "true offender id" if len(key_cols) == 1 else "repeat pattern proxy"
    out["repeat_key_fields"] = ", ".join(key_cols)
    return out


def build_hotspot_learning_table(
    df: pd.DataFrame,
    h3_resolution: int = 9,
    hotspot_quantile: float = 0.98,
    min_future_count: int = 2,
) -> tuple[pd.DataFrame, float, pd.DataFrame]:
    if df.empty:
        raise ValueError("No rows available for ML training.")
    if "created_datetime" not in df.columns:
        raise ValueError("created_datetime column is required.")

    work = add_row_scores(df.copy())
    work["created_datetime"] = pd.to_datetime(work["created_datetime"], errors="coerce", utc=True)
    work["latitude"] = pd.to_numeric(work["latitude"], errors="coerce")
    work["longitude"] = pd.to_numeric(work["longitude"], errors="coerce")
    work = work.dropna(subset=["created_datetime", "latitude", "longitude"])
    if work.empty:
        raise ValueError("No valid datetime + coordinate rows are available.")

    for col in ["police_station", "violation_type_primary", "vehicle_type", "location"]:
        if col not in work.columns:
            work[col] = "UNKNOWN"
        work[col] = work[col].fillna("UNKNOWN").astype(str)

    if "hour" not in work.columns:
        work["hour"] = work["created_datetime"].dt.hour
    if "is_peak_hour" not in work.columns:
        work["is_peak_hour"] = work["hour"].isin([8, 9, 10, 17, 18, 19, 20]).astype(int)
    if "has_junction" not in work.columns:
        work["has_junction"] = 0

    work["h3_cell"] = [_h3_cell(lat, lon, h3_resolution) for lat, lon in zip(work["latitude"], work["longitude"])]

    key_cols = _repeat_key_columns(work)
    work["_repeat_key"] = work[key_cols].astype(str).agg(" | ".join, axis=1)
    work = work.sort_values(["_repeat_key", "created_datetime"]).reset_index(drop=True)
    work["prior_repeat_count"] = work.groupby("_repeat_key").cumcount()
    work["repeat_offender_score"] = np.log1p(work["prior_repeat_count"]) * 100

    work["period"] = work["created_datetime"].dt.tz_localize(None).dt.floor("D")
    group_cols = ["h3_cell", "period"]

    numeric = (
        work.groupby(group_cols, observed=True)
        .agg(
            current_violation_count=("h3_cell", "size"),
            center_lat=("latitude", "mean"),
            center_lon=("longitude", "mean"),
            avg_severity=("severity_weight", "mean"),
            avg_vehicle_weight=("vehicle_weight", "mean"),
            peak_ratio=("is_peak_hour", "mean"),
            junction_ratio=("has_junction", "mean"),
            repeat_count_mean=("prior_repeat_count", "mean"),
            repeat_count_max=("prior_repeat_count", "max"),
            repeat_offender_score_mean=("repeat_offender_score", "mean"),
            repeat_offender_score_max=("repeat_offender_score", "max"),
        )
        .reset_index()
    )

    for col in ["police_station", "violation_type_primary", "vehicle_type", "location"]:
        numeric = numeric.merge(_top_value_by_group(work, group_cols, col), on=group_cols, how="left")
    numeric = numeric.merge(_top_numeric_by_group(work, group_cols, "hour"), on=group_cols, how="left")
    numeric = numeric.rename(columns={"hour": "dominant_hour"})

    grouped = numeric.sort_values(["h3_cell", "period"]).reset_index(drop=True)
    grouped["future_violation_count"] = grouped.groupby("h3_cell")["current_violation_count"].shift(-1)
    grouped["future_period"] = grouped.groupby("h3_cell")["period"].shift(-1)
    grouped = grouped.dropna(subset=["future_violation_count", "future_period"]).reset_index(drop=True)
    if grouped.empty:
        raise ValueError("Not enough repeated H3-cell history to create future labels.")

    grouped["day_of_week"] = grouped["period"].dt.day_name()
    grouped["month"] = grouped["period"].dt.month.astype(int)
    grouped["day"] = grouped["period"].dt.day.astype(int)
    grouped["is_weekend"] = grouped["period"].dt.dayofweek.isin([5, 6]).astype(int)

    grouped["h3_lag_1"] = grouped.groupby("h3_cell")["current_violation_count"].shift(1)
    grouped["h3_lag_2"] = grouped.groupby("h3_cell")["current_violation_count"].shift(2)
    grouped["h3_roll3_mean"] = grouped.groupby("h3_cell")["current_violation_count"].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    grouped["h3_prior_total"] = grouped.groupby("h3_cell")["current_violation_count"].transform(
        lambda s: s.shift(1).fillna(0).cumsum()
    )
    grouped["h3_prior_periods"] = grouped.groupby("h3_cell").cumcount()
    grouped["h3_prior_avg"] = _safe_div(grouped["h3_prior_total"], grouped["h3_prior_periods"])

    station_daily = (
        grouped.groupby(["police_station", "period"], observed=True)["current_violation_count"]
        .sum()
        .reset_index()
        .sort_values(["police_station", "period"])
    )
    station_daily["station_lag_1"] = station_daily.groupby("police_station")["current_violation_count"].shift(1)
    station_daily["station_roll3_mean"] = station_daily.groupby("police_station")["current_violation_count"].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    grouped = grouped.merge(
        station_daily[["police_station", "period", "station_lag_1", "station_roll3_mean"]],
        on=["police_station", "period"],
        how="left",
    )

    centers = grouped.apply(lambda r: _h3_center(r["h3_cell"], r["center_lat"], r["center_lon"]), axis=1)
    grouped["h3_center_lat"] = [c[0] for c in centers]
    grouped["h3_center_lon"] = [c[1] for c in centers]

    threshold = float(grouped["future_violation_count"].quantile(hotspot_quantile))
    threshold = max(float(min_future_count), threshold)
    grouped["future_hotspot"] = (grouped["future_violation_count"] >= threshold).astype(int)
    grouped["target_threshold"] = threshold
    grouped["risk_bucket_actual"] = np.where(grouped["future_hotspot"].eq(1), "Critical Future Hotspot", "Lower Risk")

    return grouped, threshold, build_repeat_offender_scores(df)


def _encode_features(train_df: pd.DataFrame, other_dfs: list[pd.DataFrame]) -> tuple[pd.DataFrame, list[pd.DataFrame], list[str], dict[str, dict[str, int]]]:
    numeric_features = [
        "center_lat", "center_lon", "h3_center_lat", "h3_center_lon",
        "current_violation_count", "avg_severity", "avg_vehicle_weight",
        "peak_ratio", "junction_ratio", "dominant_hour",
        "month", "day", "is_weekend",
        "h3_lag_1", "h3_lag_2", "h3_roll3_mean",
        "h3_prior_total", "h3_prior_periods", "h3_prior_avg",
        "station_lag_1", "station_roll3_mean",
        "repeat_count_mean", "repeat_count_max",
        "repeat_offender_score_mean", "repeat_offender_score_max",
    ]
    categorical_features = ["h3_cell", "police_station", "violation_type_primary", "vehicle_type", "day_of_week"]

    encoders: dict[str, dict[str, int]] = {}
    train_x = train_df.copy()
    other_x = [d.copy() for d in other_dfs]

    for col in numeric_features:
        median = pd.to_numeric(train_x[col], errors="coerce").median()
        if pd.isna(median):
            median = 0
        train_x[col] = pd.to_numeric(train_x[col], errors="coerce").fillna(median)
        for d in other_x:
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(median)

    encoded_cols = []
    for col in categorical_features:
        values = train_x[col].fillna("UNKNOWN").astype(str)
        cats = pd.Index(values.unique())
        mapping = {cat: i for i, cat in enumerate(cats)}
        encoders[col] = mapping
        enc_col = f"{col}_code"
        encoded_cols.append(enc_col)
        train_x[enc_col] = values.map(mapping).fillna(-1).astype(int)
        for d in other_x:
            d[enc_col] = d[col].fillna("UNKNOWN").astype(str).map(mapping).fillna(-1).astype(int)

    feature_cols = numeric_features + encoded_cols
    return train_x[feature_cols], [d[feature_cols] for d in other_x], feature_cols, encoders


def _build_shap_summary(model: Any, X_sample: pd.DataFrame, max_rows: int = 500) -> pd.DataFrame:
    if len(X_sample) > max_rows:
        X_sample = X_sample.sample(max_rows, random_state=42)
    if SHAP_AVAILABLE:
        try:
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(X_sample)
            if isinstance(values, list):
                values = values[-1]
            values = np.asarray(values)
            if values.ndim == 3:
                values = values[:, :, -1]
            importance = np.abs(values).mean(axis=0)
            method = "SHAP TreeExplainer mean(|SHAP value|)"
        except Exception:
            importance = getattr(model, "feature_importances_", np.zeros(X_sample.shape[1]))
            method = "XGBoost feature_importances_ fallback"
    else:
        importance = getattr(model, "feature_importances_", np.zeros(X_sample.shape[1]))
        method = "XGBoost feature_importances_ fallback; install shap for SHAP values"

    summary = pd.DataFrame({
        "feature": list(X_sample.columns),
        "mean_abs_shap": np.asarray(importance).ravel()[: X_sample.shape[1]],
        "explainability_method": method,
    }).sort_values("mean_abs_shap", ascending=False)
    summary.insert(0, "rank", range(1, len(summary) + 1))
    return summary.head(40)


def train_hotspot_model(
    df: pd.DataFrame,
    grid_size_deg: float | None = None,
    h3_resolution: int = 9,
    hotspot_quantile: float = 0.98,
    test_size: float = 0.20,
    random_state: int = 42,
) -> ModelResult:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    table, target_threshold, repeat_scores = build_hotspot_learning_table(
        df=df,
        h3_resolution=h3_resolution,
        hotspot_quantile=hotspot_quantile,
    )

    periods = np.array(sorted(table["period"].unique()))
    if len(periods) < 5:
        raise ValueError("At least 5 distinct dates are needed for robust time-based validation.")

    split_idx = max(1, int(len(periods) * (1 - test_size)))
    split_idx = min(split_idx, len(periods) - 1)
    split_period = pd.Timestamp(periods[split_idx])

    train_all = table[table["period"] < split_period].copy()
    test_df = table[table["period"] >= split_period].copy()
    if train_all.empty or test_df.empty:
        raise ValueError("Time-based split produced an empty train/test set.")
    if train_all["future_hotspot"].nunique() < 2 or test_df["future_hotspot"].nunique() < 2:
        raise ValueError("Train/test data has only one target class. Use full dataset or lower hotspot quantile.")

    train_periods = np.array(sorted(train_all["period"].unique()))
    calib_idx = max(1, int(len(train_periods) * 0.82))
    calib_idx = min(calib_idx, len(train_periods) - 1)
    calib_period = pd.Timestamp(train_periods[calib_idx])
    fit_df = train_all[train_all["period"] < calib_period].copy()
    calib_df = train_all[train_all["period"] >= calib_period].copy()
    if fit_df.empty or calib_df.empty or fit_df["future_hotspot"].nunique() < 2 or calib_df["future_hotspot"].nunique() < 2:
        fit_df = train_all.copy()
        calib_df = train_all.copy()

    X_fit, [X_calib, X_test, X_train_all], feature_cols, encoders = _encode_features(fit_df, [calib_df, test_df, train_all])
    y_fit = fit_df["future_hotspot"].astype(int).to_numpy()
    y_calib = calib_df["future_hotspot"].astype(int).to_numpy()
    y_test = test_df["future_hotspot"].astype(int).to_numpy()

    if XGBOOST_AVAILABLE:
        scale_pos_weight = max(1.0, float((y_fit == 0).sum() / max(1, (y_fit == 1).sum())))
        model = XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.10,
            subsample=0.92,
            colsample_bytree=0.92,
            min_child_weight=2,
            reg_lambda=1.2,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=2,
            random_state=random_state,
        )
        model_name = "XGBoost · Police Hotspot Risk"
    else:
        model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, random_state=random_state)
        model_name = "Fallback Gradient Boosting · install xgboost"

    model.fit(X_fit, y_fit)

    calib_score = _positive_scores(model, X_calib)
    decision_threshold = _best_threshold_for_accuracy(y_calib, calib_score)

    # Refit final model on all training data using the same encoders generated above for train_all.
    y_train_all = train_all["future_hotspot"].astype(int).to_numpy()
    if XGBOOST_AVAILABLE:
        scale_pos_weight_all = max(1.0, float((y_train_all == 0).sum() / max(1, (y_train_all == 1).sum())))
        model = XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.10,
            subsample=0.92,
            colsample_bytree=0.92,
            min_child_weight=2,
            reg_lambda=1.2,
            scale_pos_weight=scale_pos_weight_all,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=2,
            random_state=random_state,
        )
        model_name = "XGBoost · Police Hotspot Risk"
    else:
        model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, random_state=random_state)

    # Rebuild encodings on all training data for final model and test.
    X_train_final, [X_test_final], feature_cols, encoders = _encode_features(train_all, [test_df])
    model.fit(X_train_final, y_train_all)

    y_score = _positive_scores(model, X_test_final)
    y_pred = (y_score >= decision_threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(y_test, y_pred, labels=[0, 1], output_dict=True, zero_division=0)
    majority_baseline = float(max(y_test.mean(), 1 - y_test.mean()))

    try:
        fpr, tpr, roc_thresholds = roc_curve(y_test, y_score)
        roc_points = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": roc_thresholds}).to_dict(orient="records")
    except Exception:
        roc_points = []

    try:
        roc_auc = float(roc_auc_score(y_test, y_score))
    except Exception:
        roc_auc = None

    shap_summary = _build_shap_summary(model, X_train_final)

    final_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "precision_at_10": precision_at_k(y_test, y_score, 10),
        "precision_at_50": precision_at_k(y_test, y_score, 50),
    }

    metrics: dict[str, Any] = {
        "model_name": model_name,
        "algorithm_family": "XGBoost" if XGBOOST_AVAILABLE else "Fallback Gradient Boosting",
        "xgboost_enabled": bool(XGBOOST_AVAILABLE),
        "shap_enabled": bool(SHAP_AVAILABLE),
        "h3_enabled": bool(H3_AVAILABLE),
        "h3_resolution": int(h3_resolution),
        "h3_cell_count": int(table["h3_cell"].nunique()),
        "repeat_offender_scoring_enabled": True,
        "repeat_scoring_mode": repeat_scores["scoring_mode"].iloc[0] if not repeat_scores.empty else "repeat pattern proxy",
        "target": "future critical illegal-parking hotspot risk",
        "target_explanation": (
            "A H3 cell-day is labelled critical hotspot when the next observed period for the same H3 cell "
            f"has >= {target_threshold:.0f} violations. The target uses the top "
            f"{100 * (1 - hotspot_quantile):.0f}% most intense future H3 cell-days."
        ),
        **final_metrics,
        "majority_baseline_accuracy": majority_baseline,
        "decision_threshold": float(decision_threshold),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "train_rows": int(len(train_all)),
        "test_rows": int(len(test_df)),
        "feature_rows_total": int(len(table)),
        "positive_rate_train": float(train_all["future_hotspot"].mean()),
        "positive_rate_test": float(y_test.mean()),
        "split_period": str(split_period.date()),
        "date_range_train": f"{train_all['period'].min().date()} to {train_all['period'].max().date()}",
        "date_range_test": f"{test_df['period'].min().date()} to {test_df['period'].max().date()}",
        "hotspot_quantile": hotspot_quantile,
        "target_threshold": target_threshold,
        "roc_curve": roc_points,
        "shap_top_features": shap_summary.head(15).to_dict(orient="records"),
        "accuracy_claim_ready": bool(final_metrics["accuracy"] >= 0.90),
        "disclaimer": (
            "These metrics measure future illegal-parking hotspot prediction using time-based validation. "
            "They do not measure live traffic congestion accuracy because congestion ground-truth labels are not in the CSV."
        ),
    }

    predictions = test_df[[
        "period", "future_period", "h3_cell", "h3_center_lat", "h3_center_lon",
        "center_lat", "center_lon", "location", "police_station",
        "violation_type_primary", "vehicle_type", "current_violation_count",
        "future_violation_count", "future_hotspot", "repeat_count_max",
        "repeat_offender_score_max",
    ]].copy()
    predictions["predicted_hotspot"] = y_pred.astype(int)
    predictions["risk_probability"] = y_score
    predictions["risk_score"] = (predictions["risk_probability"] * 100).round(1)
    predictions["prediction_label"] = np.where(predictions["predicted_hotspot"].eq(1), "Predicted Critical Hotspot", "Lower Risk")
    predictions = predictions.sort_values("risk_probability", ascending=False).reset_index(drop=True)
    predictions.insert(0, "rank", predictions.index + 1)

    joblib.dump({
        "model": model,
        "decision_threshold": decision_threshold,
        "feature_cols": feature_cols,
        "encoders": encoders,
        "h3_resolution": h3_resolution,
        "target_threshold": target_threshold,
    }, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    shap_summary.to_csv(SHAP_SUMMARY_PATH, index=False)
    repeat_scores.head(5000).to_csv(REPEAT_OFFENDER_PATH, index=False)

    return ModelResult(
        model_name=model_name,
        model=model,
        metrics=metrics,
        predictions=predictions,
        feature_table=table,
        target_threshold=target_threshold,
        split_period=str(split_period.date()),
        shap_summary=shap_summary,
        repeat_scores=repeat_scores,
    )
