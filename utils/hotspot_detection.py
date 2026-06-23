"""
utils/hotspot_detection.py
==========================
Two hotspot-detection methods:
  1. Grid-based  (default) – fast, deterministic, demo-safe
  2. DBSCAN      (optional) – density-based spatial clustering

Grid-based method:
  Divides the bounding box of all violation points into cells of configurable
  size (default ~200 m grid). Cells with at least `min_points` violations are
  promoted as hotspot clusters.

DBSCAN method:
  Uses scikit-learn DBSCAN with haversine metric on lat/lon.
  Can be slow on >50 k rows; use with sampled data.
"""

import pandas as pd
import numpy as np
from utils.scoring import add_row_scores, compute_cluster_scores


# ---------------------------------------------------------------------------
# Grid-based hotspot detection (fast, recommended for demo)
# ---------------------------------------------------------------------------

def detect_hotspots_grid(
    df: pd.DataFrame,
    grid_size_deg: float = 0.002,   # ~200 m at equatorial regions
    min_points: int = 10,
    top_n: int = 50,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    df            : preprocessed violations DataFrame
    grid_size_deg : cell size in decimal degrees (~0.002° ≈ 220 m)
    min_points    : minimum violations per cell to qualify as a hotspot
    top_n         : return only the top N hotspots by violation count

    Returns
    -------
    DataFrame with one row per hotspot, sorted by impact_score descending.
    """
    df = add_row_scores(df)

    # Assign each point to a grid cell
    df["grid_lat"] = (df["latitude"]  / grid_size_deg).astype(int)
    df["grid_lon"] = (df["longitude"] / grid_size_deg).astype(int)

    grp = df.groupby(["grid_lat", "grid_lon"])

    summaries = []
    for (glat, glon), group in grp:
        if len(group) < min_points:
            continue

        center_lat = group["latitude"].mean()
        center_lon = group["longitude"].mean()

        # Most frequent location / police station for labelling
        location_name = (
            group["location"].mode().iloc[0]
            if "location" in group.columns and not group["location"].empty
            else "Unknown"
        )
        police_station = (
            group["police_station"].mode().iloc[0]
            if "police_station" in group.columns
            else "Unknown"
        )
        top_violation = (
            group["violation_type_primary"].mode().iloc[0]
            if "violation_type_primary" in group.columns
            else "Unknown"
        )

        peak_hour_pct = group["is_peak_hour"].mean() * 100
        junction_pct  = group["has_junction"].mean()  * 100
        avg_severity  = group["severity_weight"].mean()
        avg_vehicle   = group["vehicle_weight"].mean()

        # Peak hour
        if "hour" in group.columns:
            peak_hour = group["hour"].mode().iloc[0] if not group["hour"].isna().all() else 0
        else:
            peak_hour = 0

        summaries.append({
            "center_lat":          round(center_lat, 5),
            "center_lon":          round(center_lon, 5),
            "location_name":       str(location_name)[:60],
            "police_station":      str(police_station)[:50],
            "violation_count":     len(group),
            "top_violation_type":  str(top_violation),
            "peak_hour":           int(peak_hour),
            "peak_hour_pct":       round(peak_hour_pct, 1),
            "junction_pct":        round(junction_pct,  1),
            "avg_severity":        round(avg_severity,  2),
            "avg_vehicle_weight":  round(avg_vehicle,   2),
        })

    if not summaries:
        return pd.DataFrame()

    hotspots = pd.DataFrame(summaries)
    hotspots = hotspots.nlargest(top_n, "violation_count").reset_index(drop=True)
    hotspots = compute_cluster_scores(hotspots)
    hotspots = hotspots.sort_values("impact_score", ascending=False).reset_index(drop=True)
    hotspots.index += 1  # 1-based rank
    hotspots.insert(0, "rank", hotspots.index)
    return hotspots


# ---------------------------------------------------------------------------
# DBSCAN-based hotspot detection (optional, slower)
# ---------------------------------------------------------------------------

def detect_hotspots_dbscan(
    df: pd.DataFrame,
    eps_km: float = 0.3,
    min_samples: int = 15,
    top_n: int = 50,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    df          : preprocessed violations DataFrame
    eps_km      : neighbourhood radius in km (DBSCAN eps in haversine space)
    min_samples : minimum points to form a cluster
    top_n       : return top N clusters by violation count

    Returns
    -------
    DataFrame with one row per cluster (noise points excluded).
    """
    from sklearn.cluster import DBSCAN

    df = add_row_scores(df)
    coords = df[["latitude", "longitude"]].values
    kms_per_radian = 6371.0
    eps_rad = eps_km / kms_per_radian

    db = DBSCAN(
        eps=eps_rad,
        min_samples=min_samples,
        algorithm="ball_tree",
        metric="haversine",
    ).fit(np.radians(coords))

    df["cluster"] = db.labels_

    # Exclude noise label (-1)
    clustered = df[df["cluster"] >= 0]
    if clustered.empty:
        return pd.DataFrame()

    summaries = []
    for cid, group in clustered.groupby("cluster"):
        center_lat = group["latitude"].mean()
        center_lon = group["longitude"].mean()

        location_name = (
            group["location"].mode().iloc[0]
            if "location" in group.columns and not group["location"].empty
            else "Unknown"
        )
        police_station = (
            group["police_station"].mode().iloc[0]
            if "police_station" in group.columns
            else "Unknown"
        )
        top_violation = (
            group["violation_type_primary"].mode().iloc[0]
            if "violation_type_primary" in group.columns
            else "Unknown"
        )
        peak_hour_pct = group["is_peak_hour"].mean() * 100
        junction_pct  = group["has_junction"].mean()  * 100
        avg_severity  = group["severity_weight"].mean()
        avg_vehicle   = group["vehicle_weight"].mean()
        peak_hour = (
            int(group["hour"].mode().iloc[0])
            if "hour" in group.columns and not group["hour"].isna().all()
            else 0
        )

        summaries.append({
            "center_lat":         round(center_lat, 5),
            "center_lon":         round(center_lon, 5),
            "location_name":      str(location_name)[:60],
            "police_station":     str(police_station)[:50],
            "violation_count":    len(group),
            "top_violation_type": str(top_violation),
            "peak_hour":          peak_hour,
            "peak_hour_pct":      round(peak_hour_pct, 1),
            "junction_pct":       round(junction_pct,  1),
            "avg_severity":       round(avg_severity,  2),
            "avg_vehicle_weight": round(avg_vehicle,   2),
        })

    if not summaries:
        return pd.DataFrame()

    hotspots = pd.DataFrame(summaries)
    hotspots = hotspots.nlargest(top_n, "violation_count").reset_index(drop=True)
    hotspots = compute_cluster_scores(hotspots)
    hotspots = hotspots.sort_values("impact_score", ascending=False).reset_index(drop=True)
    hotspots.index += 1
    hotspots.insert(0, "rank", hotspots.index)
    return hotspots
