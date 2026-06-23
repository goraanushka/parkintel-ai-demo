"""
utils/data_loader.py
Handles CSV loading, basic type casting, and Streamlit caching.
All heavy I/O happens here so the rest of the app stays clean.
"""

import pandas as pd
import numpy as np
import streamlit as st
import ast
import re


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading dataset…")
def load_data(filepath: str, sample_size: int | None = None) -> pd.DataFrame:
    """
    Load the parking violations CSV from *filepath*.

    Parameters
    ----------
    filepath    : path to the CSV file
    sample_size : if not None, return a random sample of this many rows
                  (useful for fast demo runs on a normal laptop)

    Returns
    -------
    A cleaned DataFrame ready for the pre-processing pipeline.
    """
    try:
        df = pd.read_csv(filepath, low_memory=False)
    except FileNotFoundError:
        st.error(f"Dataset not found at: {filepath}\n\nPlace your CSV at `data/parking_violations.csv` and restart.")
        st.stop()
    except Exception as exc:
        st.error(f"Failed to read CSV: {exc}")
        st.stop()

    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Helpers (also used by preprocessing.py)
# ---------------------------------------------------------------------------

def safe_float(series: pd.Series) -> pd.Series:
    """Coerce a column to float, replacing errors with NaN."""
    return pd.to_numeric(series, errors="coerce")


def parse_list_column(series: pd.Series) -> pd.Series:
    """
    Some columns (e.g. violation_type) are stored as string-encoded lists:
        '["WRONG PARKING","PARKING NEAR ROAD CROSSING"]'
    This function returns a Series of Python lists.
    """
    def _parse(val):
        if pd.isna(val):
            return []
        val = str(val).strip()
        # Already a plain string – no brackets
        if not val.startswith("["):
            return [val]
        try:
            result = ast.literal_eval(val)
            if isinstance(result, list):
                return [str(v).strip() for v in result if v]
            return [str(result)]
        except Exception:
            # Fallback: strip brackets and split on comma
            cleaned = re.sub(r"[\[\]'\"]", "", val)
            parts = [p.strip() for p in cleaned.split(",") if p.strip()]
            return parts if parts else [val]

    return series.apply(_parse)
