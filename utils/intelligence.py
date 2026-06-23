"""
Operational intelligence helpers for ParkIntel AI 2.0.

These functions stay dependency-light and turn violation records plus detected
hotspots into forecast, explainability, and patrol sequencing artifacts.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from utils.scoring import add_row_scores


def _mode(series: pd.Series, fallback: str = "Unknown") -> str:
    values = series.dropna().astype(str)
    if values.empty:
        return fallback
    mode = values.mode()
    return str(mode.iloc[0]) if not mode.empty else fallback


def explain_hotspot_scores(hotspots: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    """Return score-driver narratives for the highest-risk hotspots."""
    if hotspots.empty:
        return pd.DataFrame()

    component_cols = {
        "density_score": "violation density",
        "severity_score": "violation severity",
        "peak_score": "peak-hour concentration",
        "junction_score": "junction proximity",
        "vehicle_score": "vehicle obstruction",
    }
    rows = []
    for _, row in hotspots.head(top_n).iterrows():
        available = [(label, float(row.get(col, 0))) for col, label in component_cols.items() if col in hotspots.columns]
        available = sorted(available, key=lambda item: item[1], reverse=True)
        top_drivers = [label for label, _ in available[:3]]
        rows.append({
            "rank": row.get("rank"),
            "priority": row.get("priority"),
            "impact_score": row.get("impact_score"),
            "location": row.get("location_name"),
            "police_station": row.get("police_station"),
            "primary_drivers": ", ".join(top_drivers),
            "explanation": (
                f"Risk is driven mainly by {', '.join(top_drivers)}. "
                f"The zone recorded {row.get('violation_count', 0)} violations, "
                f"with {row.get('peak_hour_pct', 0):.0f}% during peak periods."
            ),
        })
    return pd.DataFrame(rows)


def forecast_future_hotspots(
    df: pd.DataFrame,
    grid_size_deg: float = 0.002,
    horizon_days: int = 7,
    top_n: int = 50,
) -> pd.DataFrame:
    """
    Forecast near-term hotspot pressure using recent grid history.

    This is not a replacement for the supervised model; it is an operational
    forward-look for patrol planning when departments ask "where next week?".
    """
    if df.empty or "created_datetime" not in df.columns:
        return pd.DataFrame()

    work = add_row_scores(df.copy())
    work["created_datetime"] = pd.to_datetime(work["created_datetime"], errors="coerce")
    work["latitude"] = pd.to_numeric(work["latitude"], errors="coerce")
    work["longitude"] = pd.to_numeric(work["longitude"], errors="coerce")
    work = work.dropna(subset=["created_datetime", "latitude", "longitude"])
    if work.empty:
        return pd.DataFrame()

    for col in ["police_station", "violation_type_primary", "vehicle_type", "location"]:
        if col not in work.columns:
            work[col] = "Unknown"
        work[col] = work[col].fillna("Unknown").astype(str)
    if "hour" not in work.columns:
        work["hour"] = work["created_datetime"].dt.hour
    if "is_peak_hour" not in work.columns:
        work["is_peak_hour"] = work["hour"].isin([8, 9, 10, 17, 18, 19, 20]).astype(int)

    work["period"] = work["created_datetime"].dt.floor("D")
    work["grid_lat"] = np.floor(work["latitude"] / grid_size_deg).astype(int)
    work["grid_lon"] = np.floor(work["longitude"] / grid_size_deg).astype(int)
    group_cols = ["grid_lat", "grid_lon", "period"]

    daily = work.groupby(group_cols, observed=True).size().reset_index(name="count")
    latest_day = daily["period"].max()
    if pd.isna(latest_day):
        return pd.DataFrame()

    recent_start = latest_day - pd.Timedelta(days=max(horizon_days, 1) - 1)
    previous_start = recent_start - pd.Timedelta(days=max(horizon_days, 1))

    recent = daily[daily["period"].between(recent_start, latest_day)]
    previous = daily[daily["period"].between(previous_start, recent_start - pd.Timedelta(days=1))]

    recent_sum = recent.groupby(["grid_lat", "grid_lon"], observed=True)["count"].sum().rename("recent_violations")
    previous_sum = previous.groupby(["grid_lat", "grid_lon"], observed=True)["count"].sum().rename("previous_violations")
    forecast = pd.concat([recent_sum, previous_sum], axis=1).fillna(0).reset_index()
    if forecast.empty:
        return pd.DataFrame()

    forecast["trend_delta"] = forecast["recent_violations"] - forecast["previous_violations"]
    forecast["forecast_violation_count"] = (
        forecast["recent_violations"] * 0.70
        + forecast["previous_violations"] * 0.20
        + forecast["trend_delta"].clip(lower=0) * 0.35
    ).round(1)

    labels = (
        work.groupby(["grid_lat", "grid_lon"], observed=True)
        .agg(
            center_lat=("latitude", "mean"),
            center_lon=("longitude", "mean"),
            police_station=("police_station", _mode),
            location=("location", _mode),
            violation_type_primary=("violation_type_primary", _mode),
            vehicle_type=("vehicle_type", _mode),
            peak_hour_pct=("is_peak_hour", lambda s: round(float(s.mean() * 100), 1)),
            avg_severity=("severity_weight", "mean"),
            avg_vehicle_weight=("vehicle_weight", "mean"),
        )
        .reset_index()
    )
    forecast = forecast.merge(labels, on=["grid_lat", "grid_lon"], how="left")
    forecast["forecast_start"] = (latest_day + pd.Timedelta(days=1)).date().isoformat()
    forecast["forecast_end"] = (latest_day + pd.Timedelta(days=horizon_days)).date().isoformat()
    forecast["forecast_risk_score"] = (
        50 * (forecast["forecast_violation_count"] / forecast["forecast_violation_count"].max()).fillna(0)
        + 20 * (forecast["peak_hour_pct"].fillna(0) / 100)
        + 20 * (forecast["avg_severity"].fillna(1) / 5)
        + 10 * (forecast["avg_vehicle_weight"].fillna(1) / 5)
    ).round(1)
    forecast["forecast_priority"] = pd.cut(
        forecast["forecast_risk_score"],
        bins=[-1, 25, 50, 75, 101],
        labels=["Low", "Medium", "High", "Critical"],
    ).astype(str)
    forecast = forecast.sort_values(["forecast_risk_score", "forecast_violation_count"], ascending=False)
    forecast = forecast.head(top_n).reset_index(drop=True)
    forecast.insert(0, "rank", forecast.index + 1)
    return forecast


def build_patrol_routes(hotspots: pd.DataFrame, max_stops_per_station: int = 8) -> pd.DataFrame:
    """Create nearest-neighbor patrol stop sequences per police station."""
    if hotspots.empty:
        return pd.DataFrame()

    rows = []
    for station, group in hotspots.sort_values("impact_score", ascending=False).groupby("police_station", dropna=False):
        remaining = group.head(max_stops_per_station).copy().reset_index(drop=True)
        if remaining.empty:
            continue
        current_lat = float(remaining.iloc[0]["center_lat"])
        current_lon = float(remaining.iloc[0]["center_lon"])
        sequence = 1
        while not remaining.empty:
            distances = ((remaining["center_lat"] - current_lat) ** 2 + (remaining["center_lon"] - current_lon) ** 2) ** 0.5
            idx = int(distances.idxmin())
            row = remaining.loc[idx].copy()
            km_from_previous = float(distances.loc[idx] * 111.0)
            patrol_minutes = int(max(12, min(45, 10 + row.get("violation_count", 0) / 6)))
            rows.append({
                "police_station": station,
                "stop": sequence,
                "rank": row.get("rank"),
                "priority": row.get("priority"),
                "location": row.get("location_name"),
                "center_lat": row.get("center_lat"),
                "center_lon": row.get("center_lon"),
                "impact_score": row.get("impact_score"),
                "violation_count": row.get("violation_count"),
                "peak_hour": row.get("peak_hour"),
                "km_from_previous": round(km_from_previous, 2) if sequence > 1 else 0.0,
                "recommended_dwell_minutes": patrol_minutes,
            })
            current_lat = float(row.get("center_lat", current_lat))
            current_lon = float(row.get("center_lon", current_lon))
            remaining = remaining.drop(index=idx).reset_index(drop=True)
            sequence += 1

    route = pd.DataFrame(rows)
    if not route.empty:
        route["route_block"] = route["police_station"].astype(str) + " - Stop " + route["stop"].astype(str)
    return route
