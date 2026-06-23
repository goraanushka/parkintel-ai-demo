"""
utils/preprocessing.py
Cleans and enriches the raw DataFrame:
  - Parses datetimes safely
  - Extracts hour / day-of-week / month
  - Cleans lat/lon (drops invalid rows)
  - Explodes multi-value violation_type into separate rows
  - Normalises free-text fields (upper-case, strip)
"""

import pandas as pd
import numpy as np
from utils.data_loader import safe_float, parse_list_column


# ---------------------------------------------------------------------------
# Datetime helpers
# ---------------------------------------------------------------------------

def _parse_datetime(series: pd.Series) -> pd.Series:
    """Try multiple formats; fall back to NaT on failure."""
    return pd.to_datetime(series, errors="coerce", dayfirst=True)


# ---------------------------------------------------------------------------
# Main preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline.  Safe to call multiple times (idempotent).

    Returns a new DataFrame – does not mutate the input.
    """
    df = df.copy()

    # ── 1. Normalise column names ──────────────────────────────────────────
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # ── 2. Parse datetime fields ───────────────────────────────────────────
    for col in ["created_datetime", "closed_datetime", "modified_datetime",
                "action_taken_timestamp", "validation_timestamp"]:
        if col in df.columns:
            df[col] = _parse_datetime(df[col])

    # ── 3. Extract time features from created_datetime ────────────────────
    if "created_datetime" in df.columns:
        dt = df["created_datetime"]
        df["hour"]         = dt.dt.hour
        df["day_of_week"]  = dt.dt.day_name()          # Monday … Sunday
        df["month"]        = dt.dt.to_period("M").astype(str)
        df["date"]         = dt.dt.date
        df["is_peak_hour"] = dt.dt.hour.apply(
            lambda h: 1 if (8 <= h <= 10 or 17 <= h <= 20) else 0
        )
    else:
        df["hour"] = np.nan
        df["day_of_week"] = "Unknown"
        df["month"] = "Unknown"
        df["date"] = pd.NaT
        df["is_peak_hour"] = 0

    # ── 4. Clean coordinates ───────────────────────────────────────────────
    df["latitude"]  = safe_float(df.get("latitude",  pd.Series(dtype=float)))
    df["longitude"] = safe_float(df.get("longitude", pd.Series(dtype=float)))

    # Drop rows with missing or clearly bogus coordinates
    coord_mask = (
        df["latitude"].notna()  & df["longitude"].notna()  &
        (df["latitude"]  >= -90)  & (df["latitude"]  <= 90)   &
        (df["longitude"] >= -180) & (df["longitude"] <= 180)  &
        ~((df["latitude"] == 0) & (df["longitude"] == 0))
    )
    df = df[coord_mask].reset_index(drop=True)

    # ── 5. Normalise text columns ──────────────────────────────────────────
    for col in ["violation_type", "vehicle_type", "police_station",
                "junction_name", "location", "description"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # ── 6. Parse & explode violation_type (may be a JSON list string) ──────
    if "violation_type" in df.columns:
        df["violation_type_list"] = parse_list_column(df["violation_type"])
        # Exploded copy (one row per violation type) – stored as separate col
        # The original row index is preserved so we can join back if needed.
        df_exploded = df.explode("violation_type_list").copy()
        df_exploded["violation_type_clean"] = (
            df_exploded["violation_type_list"]
            .astype(str).str.upper().str.strip()
        )
        # Write the exploded column back; for mapping we keep the first type
        df["violation_type_primary"] = df["violation_type_list"].apply(
            lambda lst: lst[0].upper().strip() if lst else "UNKNOWN"
        )
    else:
        df["violation_type_primary"] = "UNKNOWN"

    # ── 7. Normalise vehicle_type ──────────────────────────────────────────
    if "vehicle_type" in df.columns:
        df["vehicle_type"] = df["vehicle_type"].str.upper().str.strip()
        df["vehicle_type"] = df["vehicle_type"].replace(
            {"NAN": "UNKNOWN", "NONE": "UNKNOWN", "": "UNKNOWN"}
        )
    else:
        df["vehicle_type"] = "UNKNOWN"

    # ── 8. Normalise junction_name ─────────────────────────────────────────
    if "junction_name" in df.columns:
        df["junction_name"] = df["junction_name"].str.strip()
        df["has_junction"] = df["junction_name"].apply(
            lambda x: 0 if (pd.isna(x) or str(x).upper() in
                            ["NAN", "NONE", "NO JUNCTION", "", "NULL"])
            else 1
        )
    else:
        df["junction_name"] = "Unknown"
        df["has_junction"] = 0

    # ── 9. Police station fill ─────────────────────────────────────────────
    if "police_station" not in df.columns:
        df["police_station"] = "Unknown"
    df["police_station"] = df["police_station"].fillna("Unknown").str.strip()

    return df


# ---------------------------------------------------------------------------
# Exploded DataFrame helper (used by trend/violation pages)
# ---------------------------------------------------------------------------

def get_exploded_violations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per (record × violation_type).
    Used for violation-type breakdown charts.
    """
    if "violation_type_list" not in df.columns:
        df = preprocess(df)
    exploded = df.explode("violation_type_list").copy()
    exploded["violation_type_clean"] = (
        exploded["violation_type_list"].astype(str).str.upper().str.strip()
    )
    return exploded
