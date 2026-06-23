"""
utils/recommendations.py
========================
Generates human-readable enforcement recommendations for each hotspot
based on its impact score, peak hour, violation type, and vehicle type.

These are RULE-BASED recommendations derived from the proxy impact score.
A production system would connect to patrol scheduling and challan systems.
"""

import pandas as pd


# ---------------------------------------------------------------------------
# Action lookup tables
# ---------------------------------------------------------------------------

ACTION_MAP = {
    "Critical": [
        "Deploy dedicated enforcement team immediately",
        "Tow repeat offender vehicles",
        "Install temporary no-parking barricades during peak hours",
        "Increase foot patrol frequency to every 30 minutes",
    ],
    "High": [
        "Deploy patrol team during identified peak hours",
        "Tow vehicles blocking carriageway",
        "Add prominent no-parking signage",
        "Issue spot challans during peak windows",
    ],
    "Medium": [
        "Schedule regular patrol during peak hours",
        "Add no-parking signage and road markings",
        "Create designated loading/unloading zone if demand is high",
        "Increase monitoring during evening peak",
    ],
    "Low": [
        "Monitor and log violations during routine patrol",
        "Review need for permanent no-parking board",
        "Include in weekly enforcement route",
    ],
}

PEAK_WINDOWS = {
    "morning": "8 AM – 11 AM",
    "evening": "5 PM – 9 PM",
    "both":    "8 AM – 11 AM and 5 PM – 9 PM",
}


# ---------------------------------------------------------------------------
# Recommendation builder
# ---------------------------------------------------------------------------

def _peak_window_label(peak_hour: int, peak_pct: float) -> str:
    """Describe the recommended patrol window."""
    morning = 8 <= int(peak_hour) <= 10
    evening = 17 <= int(peak_hour) <= 20
    if morning and peak_pct > 60:
        return PEAK_WINDOWS["morning"]
    elif evening and peak_pct > 60:
        return PEAK_WINDOWS["evening"]
    else:
        return PEAK_WINDOWS["both"]


def build_recommendations(hotspots: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the hotspot summary DataFrame and returns a new DataFrame
    with one enforcement recommendation row per hotspot.
    """
    if hotspots.empty:
        return pd.DataFrame()

    records = []
    for _, row in hotspots.iterrows():
        priority     = row.get("priority", "Low")
        location     = row.get("location_name", "Unknown location")
        police_st    = row.get("police_station", "Unknown")
        violation    = row.get("top_violation_type", "UNKNOWN")
        peak_hour    = row.get("peak_hour", 0)
        peak_pct     = row.get("peak_hour_pct", 0)
        impact_score = row.get("impact_score", 0)
        v_count      = row.get("violation_count", 0)
        rank         = row.get("rank", "-")

        window = _peak_window_label(int(peak_hour), float(peak_pct))
        actions = ACTION_MAP.get(priority, ACTION_MAP["Low"])

        narrative = (
            f"Hotspot #{rank}: {location} (under {police_st} jurisdiction). "
            f"Recorded {v_count} violations with a Congestion Risk Score of {impact_score:.1f}/100 "
            f"(Priority: {priority}). "
            f"Most frequent violation: {violation}. "
            f"Recommended patrol window: {window}. "
            f"Peak hour activity: {peak_pct:.0f}% of violations during peak periods."
        )

        records.append({
            "rank":               rank,
            "priority":           priority,
            "location":           location,
            "police_station":     police_st,
            "impact_score":       impact_score,
            "violation_count":    v_count,
            "top_violation_type": violation,
            "patrol_window":      window,
            "actions":            "; ".join(actions),
            "full_recommendation": narrative,
        })

    return pd.DataFrame(records)
