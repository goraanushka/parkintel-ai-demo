"""
utils/scoring.py
================
Calculates the **Parking Congestion Risk Score** (0–100) for each cluster/hotspot.

⚠️  PROTOTYPE DISCLAIMER
This is a PROXY congestion impact score built from parking violation records only.
It does NOT use real-time traffic data, speed data, queue length, or live sensors.
The score is designed to be a demo-friendly approximation that surfaces
enforcement priorities in the absence of live traffic feeds.

Score Formula
-------------
Impact Score =
  45% × Violation Density Score
  25% × Violation Severity Score
  15% × Peak Hour Score
  10% × Junction Factor Score
   5% × Vehicle Obstruction Score

All component scores are normalised to 0–100 before weighting.
Final score is also normalised to 0–100.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Lookup tables
# ---------------------------------------------------------------------------

SEVERITY_WEIGHTS: dict[str, int] = {
    "DOUBLE PARKING":              5,
    "PARKING IN MAIN ROAD":        5,
    "PARKING NEAR ROAD CROSSING":  4,
    "PARKING NEAR TRAFFIC LIGHT":  4,
    "PARKING NEAR ZEBRA CROSS":    4,
    "PARKING NEAR BUS STOP":       4,
    "PARKING NEAR SCHOOL":         4,
    "PARKING NEAR HOSPITAL":       4,
    "PARKING ON FOOTPATH":         3,
    "WRONG PARKING":               2,
    "NO PARKING":                  2,
}
DEFAULT_SEVERITY = 1
MAX_SEVERITY = 5

VEHICLE_WEIGHTS: dict[str, int] = {
    "BUS":        5,
    "TRUCK":      5,
    "LORRY":      5,
    "HGV":        5,
    "MAXI-CAB":   4,
    "CAR":        3,
    "VAN":        3,
    "AUTO":       2,
    "MOTORCYCLE": 1,
    "SCOOTER":    1,
}
DEFAULT_VEHICLE = 1
MAX_VEHICLE = 5

WEIGHTS = {
    "density":    0.45,
    "severity":   0.25,
    "peak_hour":  0.15,
    "junction":   0.10,
    "vehicle":    0.05,
}

PRIORITY_THRESHOLDS = {
    "Critical": 75,
    "High":     50,
    "Medium":   25,
    "Low":      0,
}


# ---------------------------------------------------------------------------
# Row-level feature helpers
# ---------------------------------------------------------------------------

def get_severity_weight(violation_type: str) -> int:
    """Return the severity weight for a single violation type string."""
    return SEVERITY_WEIGHTS.get(str(violation_type).upper().strip(), DEFAULT_SEVERITY)


def get_vehicle_weight(vehicle_type: str) -> int:
    """Return the obstruction weight for a vehicle type string."""
    return VEHICLE_WEIGHTS.get(str(vehicle_type).upper().strip(), DEFAULT_VEHICLE)


def add_row_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach per-row severity and vehicle weight columns.
    Used downstream when aggregating cluster-level scores.
    """
    df = df.copy()
    df["severity_weight"] = df["violation_type_primary"].apply(get_severity_weight)
    df["vehicle_weight"]  = df["vehicle_type"].apply(get_vehicle_weight)
    return df


# ---------------------------------------------------------------------------
# Cluster-level score computation
# ---------------------------------------------------------------------------

def _norm(series: pd.Series) -> pd.Series:
    """Min-max normalise a numeric Series to [0, 100]. Handles zero-range."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(50.0, index=series.index)  # all same → mid-score
    return (series - mn) / (mx - mn) * 100


def compute_cluster_scores(cluster_df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a DataFrame of cluster summaries (one row per cluster/hotspot),
    compute the final Impact Score (0–100) and assign a Priority label.

    Expected columns in cluster_df:
        violation_count, avg_severity, peak_hour_pct,
        junction_pct, avg_vehicle_weight

    Returns the same DataFrame with added columns:
        density_score, severity_score, peak_score, junction_score,
        vehicle_score, impact_score, priority
    """
    df = cluster_df.copy()

    # Component scores normalised to 0–100
    df["density_score"]   = _norm(df["violation_count"])
    df["severity_score"]  = _norm(df["avg_severity"])
    df["peak_score"]      = _norm(df["peak_hour_pct"])
    df["junction_score"]  = _norm(df["junction_pct"])
    df["vehicle_score"]   = _norm(df["avg_vehicle_weight"])

    # Weighted composite
    df["impact_score"] = (
        WEIGHTS["density"]   * df["density_score"]  +
        WEIGHTS["severity"]  * df["severity_score"] +
        WEIGHTS["peak_hour"] * df["peak_score"]     +
        WEIGHTS["junction"]  * df["junction_score"] +
        WEIGHTS["vehicle"]   * df["vehicle_score"]
    )
    # Re-normalise composite to 0–100
    df["impact_score"] = _norm(df["impact_score"]).round(1)

    # Priority label
    def _priority(score):
        for label, threshold in PRIORITY_THRESHOLDS.items():
            if score >= threshold:
                return label
        return "Low"

    df["priority"] = df["impact_score"].apply(_priority)
    return df


# ---------------------------------------------------------------------------
# Peak hour helper
# ---------------------------------------------------------------------------

def is_peak_hour(hour) -> bool:
    """True if *hour* falls in the morning or evening peak windows."""
    try:
        h = int(hour)
        return (8 <= h <= 10) or (17 <= h <= 20)
    except (TypeError, ValueError):
        return False
