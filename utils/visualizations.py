"""
utils/visualizations.py
=======================
All Plotly chart + PyDeck/Folium map factory functions.
Each function returns a figure or map object that app.py renders.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Colour palette ─────────────────────────────────────────────────────────────
ACCENT      = "#FF4B4B"   # Streamlit red-ish
SECONDARY   = "#0068C9"   # Blue
NEUTRAL     = "#262730"   # Near-black
BG_CARD     = "#1E1E2E"   # Dark card bg (used in dark-mode hints)
PRIORITY_COLORS = {
    "Critical": "#E63946",
    "High":     "#F4A261",
    "Medium":   "#457B9D",
    "Low":      "#2DC653",
}

CHART_TEMPLATE = "plotly_dark"  # looks sharp in Streamlit dark theme


# ---------------------------------------------------------------------------
# 1. Heatmap / Map helpers
# ---------------------------------------------------------------------------

def render_pydeck_heatmap(df: pd.DataFrame, lat_col="latitude", lon_col="longitude"):
    """
    Render a PyDeck HeatmapLayer.  Returns a pdk.Deck object.
    If PyDeck is unavailable, falls back gracefully.
    """
    try:
        import pydeck as pdk

        layer = pdk.Layer(
            "HeatmapLayer",
            data=df[[lat_col, lon_col]].dropna(),
            get_position=[lon_col, lat_col],
            aggregation="MEAN",
            radiusPixels=30,
            opacity=0.8,
            colorRange=[
                [255, 255, 178, 80],
                [254, 204, 92, 140],
                [253, 141, 60, 180],
                [240, 59, 32, 220],
                [189, 0, 38, 255],
            ],
        )
        view = pdk.ViewState(
            latitude=df[lat_col].median(),
            longitude=df[lon_col].median(),
            zoom=11,
            pitch=0,
        )
        return pdk.Deck(layers=[layer], initial_view_state=view,
                        map_style="mapbox://styles/mapbox/dark-v10")
    except ImportError:
        st.warning("PyDeck not installed. Showing scatter map instead.")
        return None


def render_folium_heatmap(df: pd.DataFrame, lat_col="latitude", lon_col="longitude"):
    """
    Render a Folium HeatMap.  Returns a folium.Map object.
    """
    import folium
    from folium.plugins import HeatMap

    center_lat = df[lat_col].median()
    center_lon = df[lon_col].median()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=12,
                   tiles="CartoDB dark_matter")

    heat_data = df[[lat_col, lon_col]].dropna().values.tolist()
    HeatMap(heat_data, radius=10, blur=12, min_opacity=0.4,
            gradient={0.4: "blue", 0.65: "orange", 1: "red"}).add_to(m)
    return m


def render_hotspot_map(hotspots: pd.DataFrame):
    """Scatter map of hotspot cluster centres, coloured by priority."""
    import pydeck as pdk

    color_map = {
        "Critical": [230, 57, 70, 220],
        "High":     [244, 162, 97, 200],
        "Medium":   [69, 123, 157, 200],
        "Low":      [45, 198, 83, 180],
    }
    hotspots = hotspots.copy()
    hotspots["color"] = hotspots["priority"].map(color_map).fillna(
        pd.Series([[150, 150, 150, 180]] * len(hotspots))
    )
    hotspots["radius"] = (hotspots["violation_count"] / hotspots["violation_count"].max() * 300 + 50).astype(int)

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=hotspots,
        get_position=["center_lon", "center_lat"],
        get_color="color",
        get_radius="radius",
        pickable=True,
        opacity=0.85,
    )
    view = pdk.ViewState(
        latitude=hotspots["center_lat"].median(),
        longitude=hotspots["center_lon"].median(),
        zoom=11,
        pitch=30,
    )
    return pdk.Deck(
        layers=[layer],
        initial_view_state=view,
        map_style="mapbox://styles/mapbox/dark-v10",
        tooltip={
            "html": "<b>Rank #{rank}</b><br/>"
                    "Location: {location_name}<br/>"
                    "Violations: {violation_count}<br/>"
                    "Impact Score: {impact_score}<br/>"
                    "Priority: {priority}",
            "style": {"backgroundColor": "#1E1E2E", "color": "white"},
        },
    )


# ---------------------------------------------------------------------------
# 2. Trend charts
# ---------------------------------------------------------------------------

def chart_hourly_trend(df: pd.DataFrame) -> go.Figure:
    hourly = df.groupby("hour").size().reset_index(name="count")
    fig = px.bar(hourly, x="hour", y="count",
                 title="Violations by Hour of Day",
                 labels={"hour": "Hour", "count": "Violations"},
                 color="count", color_continuous_scale="OrRd",
                 template=CHART_TEMPLATE)
    # Shade peak hours
    for start, end in [(8, 10), (17, 20)]:
        fig.add_vrect(x0=start - 0.5, x1=end + 0.5,
                      fillcolor="rgba(255,75,75,0.15)", line_width=0,
                      annotation_text="Peak" if start == 8 else "",
                      annotation_position="top left")
    fig.update_layout(coloraxis_showscale=False, margin=dict(t=50, b=20))
    return fig


def chart_day_of_week(df: pd.DataFrame) -> go.Figure:
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = df.groupby("day_of_week").size().reset_index(name="count")
    dow["day_of_week"] = pd.Categorical(dow["day_of_week"], categories=day_order, ordered=True)
    dow = dow.sort_values("day_of_week")
    fig = px.bar(dow, x="day_of_week", y="count",
                 title="Violations by Day of Week",
                 labels={"day_of_week": "Day", "count": "Violations"},
                 color="count", color_continuous_scale="Blues",
                 template=CHART_TEMPLATE)
    fig.update_layout(coloraxis_showscale=False, margin=dict(t=50, b=20))
    return fig


def chart_top_police_stations(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    ps = df.groupby("police_station").size().nlargest(top_n).reset_index(name="count")
    fig = px.bar(ps, x="count", y="police_station", orientation="h",
                 title=f"Top {top_n} Police Stations by Violations",
                 labels={"count": "Violations", "police_station": "Police Station"},
                 color="count", color_continuous_scale="Reds",
                 template=CHART_TEMPLATE)
    fig.update_layout(yaxis=dict(autorange="reversed"),
                      coloraxis_showscale=False, margin=dict(t=50, b=20))
    return fig


def chart_top_violation_types(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    vt = df.groupby("violation_type_primary").size().nlargest(top_n).reset_index(name="count")
    fig = px.bar(vt, x="count", y="violation_type_primary", orientation="h",
                 title=f"Top {top_n} Violation Types",
                 labels={"count": "Violations", "violation_type_primary": "Violation Type"},
                 color="count", color_continuous_scale="Oranges",
                 template=CHART_TEMPLATE)
    fig.update_layout(yaxis=dict(autorange="reversed"),
                      coloraxis_showscale=False, margin=dict(t=50, b=20))
    return fig


def chart_top_vehicle_types(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    vt = df.groupby("vehicle_type").size().nlargest(top_n).reset_index(name="count")
    fig = px.pie(vt, names="vehicle_type", values="count",
                 title=f"Top {top_n} Vehicle Types",
                 color_discrete_sequence=px.colors.qualitative.Bold,
                 template=CHART_TEMPLATE)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(showlegend=False, margin=dict(t=50, b=20))
    return fig


def chart_monthly_trend(df: pd.DataFrame) -> go.Figure:
    if "month" not in df.columns or df["month"].eq("Unknown").all():
        return go.Figure().update_layout(title="Monthly trend unavailable (no datetime column)")
    monthly = df.groupby("month").size().reset_index(name="count").sort_values("month")
    fig = px.line(monthly, x="month", y="count",
                  title="Monthly Violation Trend",
                  labels={"month": "Month", "count": "Violations"},
                  markers=True, template=CHART_TEMPLATE,
                  color_discrete_sequence=[ACCENT])
    fig.update_layout(margin=dict(t=50, b=40), xaxis_tickangle=-45)
    return fig


# ---------------------------------------------------------------------------
# 3. Hotspot / Impact Score charts
# ---------------------------------------------------------------------------

def chart_impact_score_distribution(hotspots: pd.DataFrame) -> go.Figure:
    fig = px.histogram(hotspots, x="impact_score", nbins=20,
                       color="priority",
                       color_discrete_map=PRIORITY_COLORS,
                       title="Distribution of Congestion Impact Scores",
                       labels={"impact_score": "Impact Score (0–100)", "count": "Hotspots"},
                       template=CHART_TEMPLATE)
    fig.update_layout(barmode="overlay", bargap=0.1, margin=dict(t=50, b=20))
    return fig


def chart_score_breakdown(hotspot_row: pd.Series) -> go.Figure:
    """Radar/spider chart for a single hotspot's component scores."""
    cats = ["Density", "Severity", "Peak Hour", "Junction", "Vehicle"]
    vals = [
        hotspot_row.get("density_score",  0),
        hotspot_row.get("severity_score", 0),
        hotspot_row.get("peak_score",     0),
        hotspot_row.get("junction_score", 0),
        hotspot_row.get("vehicle_score",  0),
    ]
    vals += [vals[0]]  # close the polygon
    cats += [cats[0]]
    fig = go.Figure(go.Scatterpolar(r=vals, theta=cats, fill="toself",
                                    line_color=ACCENT))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Impact Score Breakdown",
        template=CHART_TEMPLATE,
        margin=dict(t=60, b=20),
    )
    return fig


def chart_priority_distribution(hotspots: pd.DataFrame) -> go.Figure:
    pc = hotspots["priority"].value_counts().reset_index()
    pc.columns = ["priority", "count"]
    fig = px.pie(pc, names="priority", values="count",
                 title="Hotspot Priority Distribution",
                 color="priority",
                 color_discrete_map=PRIORITY_COLORS,
                 template=CHART_TEMPLATE)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(showlegend=True, margin=dict(t=50, b=20))
    return fig
