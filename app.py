"""
ParkIntel AI — Police & Traffic Command Dashboard
=================================================
Final submission prototype for illegal-parking hotspot intelligence,
traffic enforcement planning, and genuine ML validation.

Run:
    python -m streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data_loader import load_data
from utils.preprocessing import preprocess
from utils.hotspot_detection import detect_hotspots_grid
from utils.recommendations import build_recommendations
from utils.ml_model import train_hotspot_model, METRICS_PATH, PREDICTIONS_PATH, SHAP_SUMMARY_PATH, REPEAT_OFFENDER_PATH
from utils.intelligence import explain_hotspot_scores, forecast_future_hotspots, build_patrol_routes


# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ParkIntel AI · Police Traffic Control Room",
    page_icon="👮‍♂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
DEFAULT_CSV_PATH = DATA_DIR / "parking_violations.csv"

px.defaults.template = "plotly_dark"


# -----------------------------------------------------------------------------
# Professional police + traffic UI styling
# -----------------------------------------------------------------------------
st.markdown(
    """

<style>
:root {
  --bg:#07111F;
  --bg2:#0A1930;
  --panel:#0D1F3A;
  --panel2:#102A4C;
  --police:#2563EB;
  --cyan:#22D3EE;
  --red:#F43F5E;
  --amber:#F59E0B;
  --green:#22C55E;
  --white:#F8FAFC;
  --muted:#9CB6D8;
  --line:rgba(148, 163, 184, .22);
  --glass:rgba(13,31,58,.78);
  --shadow:0 24px 70px rgba(0,0,0,.33);
}

html, body, [class*="css"] {
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.stApp {
  background:
    radial-gradient(circle at 22% -10%, rgba(34,211,238,.20), transparent 28%),
    radial-gradient(circle at 88% 3%, rgba(244,63,94,.13), transparent 25%),
    radial-gradient(circle at 55% 100%, rgba(37,99,235,.18), transparent 34%),
    linear-gradient(135deg, #06101E 0%, #08162A 45%, #0B1020 100%) !important;
  color:var(--white);
}
.block-container { max-width: 1580px; padding: 1.2rem 2rem 3rem; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: rgba(6,16,30,.78) !important;
  backdrop-filter: blur(20px);
  border-bottom:1px solid rgba(148,163,184,.15);
}
header[data-testid="stHeader"] * { color:#EAF4FF !important; }

/* POLICE CONTROL SIDEBAR */
section[data-testid="stSidebar"] {
  background:
    radial-gradient(circle at 82% 0%, rgba(34,211,238,.28), transparent 22%),
    linear-gradient(180deg, #051326 0%, #061B3A 42%, #030A15 100%) !important;
  border-right: 1px solid rgba(148,163,184,.22);
  box-shadow: 26px 0 70px rgba(0,0,0,.38);
}
section[data-testid="stSidebar"] * { color: #EAF4FF !important; }
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span { color: #C8DFFF !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #FFFFFF !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.14); }
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-testid="stFileUploader"] section {
  background: rgba(255,255,255,.065) !important;
  border: 1px solid rgba(148,163,184,.20) !important;
  border-radius: 16px !important;
  color:#fff !important;
}
section[data-testid="stSidebar"] .stButton button {
  background: linear-gradient(135deg, #2563EB, #22D3EE) !important;
  color: #FFFFFF !important;
  border: 0 !important;
  border-radius: 14px !important;
  font-weight: 900 !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  background: rgba(255,255,255,.065);
  border: 1px solid rgba(148,163,184,.16);
  border-radius: 18px;
  padding: .65rem .7rem;
  margin-bottom: .42rem;
  transition: all .16s ease;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,.02);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: rgba(34,211,238,.16);
  border-color: rgba(34,211,238,.45);
  transform: translateX(3px);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(135deg, rgba(37,99,235,.45), rgba(34,211,238,.16));
  border-color: rgba(34,211,238,.62);
  box-shadow: 0 12px 32px rgba(37,99,235,.20);
}
.side-badge {
  border-radius: 30px;
  padding: 1.25rem;
  margin: .45rem 0 1.2rem;
  background:
    linear-gradient(135deg, rgba(37,99,235,.42), rgba(3,10,21,.94)),
    repeating-linear-gradient(135deg, rgba(255,255,255,.08) 0 2px, transparent 2px 11px);
  border: 1px solid rgba(148,163,184,.22);
  box-shadow: 0 22px 52px rgba(0,0,0,.32);
  position: relative;
  overflow:hidden;
}
.side-badge:before { content:""; position:absolute; inset:0; background:linear-gradient(90deg, rgba(37,99,235,.35), transparent, rgba(244,63,94,.22)); opacity:.7; }
.side-title, .side-sub { position:relative; z-index:1; }
.side-title { font-size: 1.55rem; font-weight: 1000; letter-spacing: -.055em; line-height: 1.05; color:white; }
.side-sub { font-size:.86rem; color:#CFE6FF !important; line-height:1.58; margin-top:.6rem; font-weight:690; }
.side-status {
  border-radius: 20px; padding:.88rem; margin:.8rem 0 1rem;
  background: rgba(255,255,255,.07); border:1px solid rgba(148,163,184,.18);
}
.side-status b { color:white !important; }
.side-grid { display:grid; grid-template-columns:1fr 1fr; gap:.58rem; margin-top:.72rem; }
.side-mini { background: rgba(255,255,255,.065); border:1px solid rgba(148,163,184,.17); border-radius:17px; padding:.76rem; }
.side-mini b { display:block; font-size:1.08rem; color:#fff; }
.side-mini span { font-size:.66rem; text-transform:uppercase; letter-spacing:.11em; color:#A9C8FF !important; font-weight:900; }

/* MAIN COMMAND UI */
.command-strip {
  display:flex; align-items:center; justify-content:space-between; gap:1rem;
  background: rgba(13,31,58,.84);
  border: 1px solid var(--line);
  border-radius: 28px;
  padding: .96rem 1.05rem;
  box-shadow: var(--shadow);
  margin-bottom: 1.1rem;
  backdrop-filter: blur(18px);
}
.brand-lockup { display:flex; align-items:center; gap:.8rem; font-weight:1000; letter-spacing:-.045em; color:var(--white); }
.badge-icon { width:46px; height:46px; border-radius:17px; display:grid; place-items:center; color:white; background:linear-gradient(135deg, var(--police), var(--cyan)); box-shadow:0 0 0 1px rgba(255,255,255,.12), 0 14px 34px rgba(34,211,238,.18); }
.status-pills { display:flex; flex-wrap:wrap; gap:.55rem; justify-content:flex-end; }
.pill { display:inline-flex; align-items:center; gap:.42rem; padding:.54rem .8rem; border-radius:999px; background:rgba(255,255,255,.07); border:1px solid rgba(148,163,184,.18); box-shadow:0 10px 28px rgba(0,0,0,.18); color:#EAF4FF; font-weight:900; font-size:.80rem; }
.signal { display:inline-grid; place-items:center; width:11px; height:11px; border-radius:50%; box-shadow:0 0 0 4px rgba(34,197,94,.13), 0 0 14px rgba(34,197,94,.65); background:var(--green); }
.signal.warn { background:var(--amber); box-shadow:0 0 0 4px rgba(245,158,11,.14), 0 0 14px rgba(245,158,11,.62); }
.signal.red { background:var(--red); box-shadow:0 0 0 4px rgba(244,63,94,.14), 0 0 14px rgba(244,63,94,.62); }

.hero {
  position:relative; overflow:hidden;
  padding: 2.25rem 2.35rem;
  border-radius: 36px;
  background:
    radial-gradient(circle at 88% 10%, rgba(34,211,238,.24), transparent 30%),
    radial-gradient(circle at 96% 90%, rgba(244,63,94,.15), transparent 24%),
    linear-gradient(135deg, rgba(16,42,76,.96) 0%, rgba(8,22,42,.98) 54%, rgba(3,10,21,.96) 100%);
  border:1px solid rgba(148,163,184,.22);
  box-shadow:0 30px 84px rgba(0,0,0,.35);
  margin-bottom:1rem;
}
.hero:before { content:""; position:absolute; inset:0; background:repeating-linear-gradient(110deg, transparent 0 18px, rgba(255,255,255,.035) 18px 20px); opacity:.55; }
.hero:after { content:""; position:absolute; right:-115px; bottom:-125px; width:350px; height:350px; border-radius:50%; background:linear-gradient(135deg, rgba(37,99,235,.25), rgba(34,211,238,.09)); box-shadow: inset 0 0 60px rgba(255,255,255,.05); }
.eyebrow { position:relative; z-index:1; display:inline-flex; gap:.45rem; align-items:center; padding:.5rem .85rem; border-radius:999px; background:rgba(34,211,238,.13); border:1px solid rgba(34,211,238,.35); color:#A5F3FC; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; font-weight:1000; }
.hero h1 { position:relative; z-index:1; margin:.9rem 0 .78rem; max-width:1130px; color:#F8FAFC; font-weight:1000; letter-spacing:-.075em; line-height:.94; font-size:clamp(2.15rem, 4.35vw, 4.65rem); }
.hero p { position:relative; z-index:1; max-width:1070px; color:#B9CBE7; line-height:1.74; font-size:1.05rem; font-weight:580; }
.hero-row { position:relative; z-index:1; display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1rem; }
.page-head { background:var(--glass); border:1px solid var(--line); border-radius:30px; padding:1.28rem 1.5rem; box-shadow:var(--shadow); margin-bottom:1rem; backdrop-filter: blur(18px); }
.page-head h2 { margin:.55rem 0 .28rem; font-size:clamp(1.72rem,2.7vw,2.95rem); color:#F8FAFC; font-weight:1000; letter-spacing:-.058em; line-height:1.05; }
.page-head p { margin:0; color:#B9CBE7; max-width:1100px; line-height:1.68; font-weight:560; }
.metric-card { background:linear-gradient(180deg, rgba(16,42,76,.94), rgba(13,31,58,.90)); border:1px solid rgba(148,163,184,.20); border-radius:26px; padding:1.05rem 1.08rem; min-height:130px; box-shadow:0 18px 45px rgba(0,0,0,.26); position:relative; overflow:hidden; }
.metric-card:before { content:""; position:absolute; top:0; left:0; right:0; height:5px; background:linear-gradient(90deg, var(--police), var(--cyan), var(--amber), var(--red)); }
.metric-card:after { content:""; position:absolute; right:-40px; bottom:-52px; width:120px; height:120px; border-radius:50%; background:rgba(34,211,238,.08); }
.metric-icon { width:43px; height:43px; border-radius:16px; display:grid; place-items:center; background:rgba(37,99,235,.18); border:1px solid rgba(34,211,238,.20); font-size:1.15rem; margin-bottom:.68rem; }
.metric-value { color:#FFFFFF; font-size:clamp(1.45rem,2.35vw,2.2rem); line-height:1; font-weight:1000; letter-spacing:-.055em; }
.metric-label { margin-top:.5rem; color:#A9C8FF; font-size:.70rem; letter-spacing:.12em; text-transform:uppercase; font-weight:1000; }
.card { background:rgba(13,31,58,.86); border:1px solid rgba(148,163,184,.20); border-radius:26px; padding:1.14rem; box-shadow:0 18px 45px rgba(0,0,0,.25); margin-bottom:1rem; backdrop-filter: blur(14px); }
.card h3, .card h4 { color:#F8FAFC; margin:.05rem 0 .58rem; letter-spacing:-.032em; }
.card p { color:#B9CBE7; line-height:1.68; margin:.25rem 0; }
.section-title { font-size:1.14rem; color:#F8FAFC; font-weight:1000; letter-spacing:-.025em; margin:1.2rem 0 .72rem; }
.workflow-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.92rem; margin:1rem 0 1.15rem; }
.workflow-step { background:rgba(13,31,58,.86); border:1px solid rgba(148,163,184,.20); border-radius:26px; padding:1rem; box-shadow:0 18px 42px rgba(0,0,0,.24); }
.step-no { width:38px; height:38px; border-radius:14px; display:grid; place-items:center; background:linear-gradient(135deg,var(--police),var(--cyan)); color:white; font-weight:1000; margin-bottom:.72rem; }
.workflow-step b { color:#fff; display:block; margin-bottom:.35rem; }
.workflow-step span { color:#B9CBE7; line-height:1.58; font-size:.88rem; }
.notice { border-radius:24px; padding:1.05rem 1.18rem; background:rgba(37,99,235,.14); border:1px solid rgba(34,211,238,.22); color:#DFF7FF; font-weight:680; line-height:1.64; margin:.82rem 0 1rem; }
.warn { background:rgba(245,158,11,.13); border-color:rgba(245,158,11,.32); color:#FFE7B0; }
.good { background:rgba(34,197,94,.13); border-color:rgba(34,197,94,.28); color:#C8FCDC; }
.danger { background:rgba(244,63,94,.12); border-color:rgba(244,63,94,.30); color:#FFD3DC; }
.priority-critical { border-left:6px solid #F43F5E; }
.priority-high { border-left:6px solid #F59E0B; }
.priority-medium { border-left:6px solid #22D3EE; }
.priority-low { border-left:6px solid #22C55E; }
[data-testid="stDataFrame"] { border-radius: 18px; overflow: hidden; box-shadow: 0 16px 42px rgba(0,0,0,.24); }
.stPlotlyChart { border-radius: 22px; overflow:hidden; }
.stExpander { background:rgba(13,31,58,.62) !important; border:1px solid rgba(148,163,184,.18) !important; border-radius:20px !important; }
.stTabs [data-baseweb="tab-list"] { gap:.4rem; }
.stTabs [data-baseweb="tab"] { background:rgba(255,255,255,.06); border-radius:999px; color:#C8DFFF; border:1px solid rgba(148,163,184,.18); }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,rgba(37,99,235,.55),rgba(34,211,238,.18)); color:white; border-color:rgba(34,211,238,.42); }

.road-strip { margin-top: 1rem; height: 12px; border-radius: 999px; background: repeating-linear-gradient(90deg, rgba(15,23,42,.95) 0 30px, rgba(255,255,255,.85) 30px 42px); border:1px solid rgba(148,163,184,.20); box-shadow: inset 0 0 10px rgba(0,0,0,.25); }
.cop-grid { display:grid; grid-template-columns:1fr 1fr; gap:.45rem; margin-top:.9rem; position:relative; z-index:1; }
.cop-pill { border-radius:999px; padding:.48rem .7rem; text-align:center; font-size:.76rem; font-weight:900; letter-spacing:.03em; color:#fff; background:rgba(255,255,255,.08); border:1px solid rgba(148,163,184,.16); }
.traffic-row { position:relative; z-index:1; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; margin-top:1.15rem; }
.traffic-card { background:rgba(255,255,255,.05); border:1px solid rgba(148,163,184,.18); border-radius:22px; padding:1rem; box-shadow:0 14px 34px rgba(0,0,0,.20); }
.traffic-card b { display:block; color:#fff; margin-top:.55rem; margin-bottom:.25rem; }
.traffic-card small { color:#C8DFFF; line-height:1.5; font-size:.84rem; }
.traffic-light { width:54px; padding:.45rem; border-radius:18px; background:linear-gradient(180deg,#0f172a,#1e293b); border:1px solid rgba(148,163,184,.24); display:flex; flex-direction:column; gap:.35rem; box-shadow:inset 0 0 18px rgba(0,0,0,.28); }
.traffic-light span { display:block; width:16px; height:16px; border-radius:50%; }
.traffic-light .red { background:#ef4444; box-shadow:0 0 14px rgba(239,68,68,.55); }
.traffic-light .amber { background:#f59e0b; box-shadow:0 0 14px rgba(245,158,11,.55); }
.traffic-light .green { background:#22c55e; box-shadow:0 0 14px rgba(34,197,94,.55); }
.cop-emoji { width:54px; height:54px; border-radius:18px; display:grid; place-items:center; font-size:1.7rem; background:linear-gradient(135deg,rgba(37,99,235,.3),rgba(34,211,238,.1)); border:1px solid rgba(34,211,238,.22); }

@media(max-width:920px){ .workflow-grid{grid-template-columns:1fr;} .traffic-row{grid-template-columns:1fr;} .command-strip{align-items:flex-start; flex-direction:column;} .status-pills{justify-content:flex-start;} }
</style>

""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def fmt_num(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return str(value)


def pct(value: Any) -> str:
    if value is None:
        return "—"
    try:
        if np.isnan(float(value)):
            return "—"
        return f"{float(value) * 100:.1f}%"
    except Exception:
        return "—"


def metric_card(icon: str, value: str, label: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(eyebrow: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="page-head">
            <span class="eyebrow">{eyebrow}</span>
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(text: str):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def top_status_bar(record_count: int | None, csv_path: str):
    if record_count is None:
        record_badge = '<span class="signal warn"></span> Dataset required'
    else:
        record_badge = f'<span class="signal"></span> {fmt_num(record_count)} records ready'
    st.markdown(
        f"""
        <div class="command-strip">
            <div class="brand-lockup"><div class="badge-icon">🚔</div><div>ParkIntel AI · Police Traffic Control Room Center</div></div>
            <div class="status-pills">
                <span class="pill"><span class="signal"></span> Police command active</span>
                <span class="pill">{record_badge}</span>
                <span class="pill">📁 {csv_path}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig, height: int = 430):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Inter, Arial", color="#EAF4FF"),
        margin=dict(l=20, r=20, t=55, b=25),
        title_font=dict(size=18, color="#F8FAFC"),
    )
    return fig


def top_bar(df: pd.DataFrame, col: str, title: str, top_n: int = 10, color_scale: str = "Blues"):
    if col not in df.columns or df.empty:
        return style_fig(px.bar(title=title))
    data = df.groupby(col).size().nlargest(top_n).reset_index(name="count")
    fig = px.bar(data, x="count", y=col, orientation="h", color="count", color_continuous_scale=color_scale, title=title)
    fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
    return style_fig(fig)


def chart_card(title: str, fig):
    st.markdown(f'<div class="card"><h3>{title}</h3>', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


def load_metrics_from_disk() -> dict[str, Any] | None:
    path = Path(METRICS_PATH)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_predictions_from_disk() -> pd.DataFrame:
    path = Path(PREDICTIONS_PATH)
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def load_shap_from_disk() -> pd.DataFrame:
    path = Path(SHAP_SUMMARY_PATH)
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def load_repeat_scores_from_disk() -> pd.DataFrame:
    path = Path(REPEAT_OFFENDER_PATH)
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def find_csv(default: Path) -> Path | None:
    if default.exists():
        return default
    candidates = sorted(DATA_DIR.glob("*.csv"))
    if candidates:
        return candidates[0]
    root_candidates = sorted(Path(".").glob("*.csv"))
    if root_candidates:
        return root_candidates[0]
    return None


# -----------------------------------------------------------------------------
# Sidebar: reliable command switches and dataset control
# -----------------------------------------------------------------------------
MODULES = [
    "🏛️ Police Control Room",
    "🛣️ Hotspot Map",
    "🔥 Hotspot Detection",
    "🚥 Traffic Trends",
    "🚓 Enforcement Dispatch",
    "🎯 Prediction Lab",
    "🧠 Explainability & H3",
    "🧾 Submission Brief",
]

with st.sidebar:
    st.markdown(
        """
        <div class="side-badge">
          <div class="side-title">👮‍♂️ ParkIntel AI</div>
          <div class="side-sub">Police traffic dashboard for hotspot prediction and smart enforcement.</div>
          <div class="road-strip"></div>
          <div class="cop-grid">
            <div class="cop-pill">👮 Patrol</div>
            <div class="cop-pill">🚓 Response</div>
            <div class="cop-pill">🚦 Signals</div>
            <div class="cop-pill">🛣️ Roads</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 👮‍♂️ Police Command Dashboard")
    page = st.radio("Select control-room page", MODULES, index=0, key="parkintel_module")

    st.markdown("---")
    st.markdown("### 🗂️ Case File & Dataset Control")
    uploaded_file = st.file_uploader("Upload police parking violation CSV", type=["csv"])

    discovered = find_csv(DEFAULT_CSV_PATH)
    default_path_text = str(discovered if discovered is not None else DEFAULT_CSV_PATH)
    csv_path_text = st.text_input("CSV path", value=default_path_text, help="Default expected path is data/parking_violations.csv")

    sample_choice = st.selectbox(
        "Processing mode",
        ["Full dataset", "100,000 rows", "50,000 rows", "10,000 rows"],
        index=0,
        help="Use Full dataset for final submission and model validation. Use smaller samples for quick laptop demos.",
    )
    sample_size = None if sample_choice == "Full dataset" else int(sample_choice.split()[0].replace(",", ""))

    st.markdown("---")
    st.markdown("### 🎯 Prediction & Accuracy Settings")
    hotspot_quantile = st.slider("Critical hotspot target", 0.90, 0.98, 0.98, 0.01, help="0.98 means the model predicts the top 2% most critical future hotspot cells.")
    test_size = st.slider("Newest-period test share", 0.10, 0.35, 0.20, 0.05)
    h3_resolution = st.slider("H3 geospatial resolution", 7, 10, 9, 1, help="Higher H3 resolution creates smaller road-area cells.")
    st.caption("Backend: XGBoost + SHAP + H3 + repeat-offender scoring")
    st.caption("Accuracy is validated with time-based testing; Precision@K and SHAP are shown for hotspot ranking quality.")

# Save uploaded CSV to the official project path.
if uploaded_file is not None:
    DEFAULT_CSV_PATH.write_bytes(uploaded_file.getvalue())
    csv_path_text = str(DEFAULT_CSV_PATH)

csv_path = Path(csv_path_text)


# -----------------------------------------------------------------------------
# Data loading and preprocessing
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and cleaning police violation records…")
def get_clean_data(path: str, sample: int | None) -> pd.DataFrame:
    raw = load_data(path, sample_size=sample)
    return preprocess(raw)


df: pd.DataFrame | None = None
load_error: str | None = None
if csv_path.exists():
    try:
        df = get_clean_data(str(csv_path), sample_size)
        if df.empty:
            load_error = "CSV was found, but no valid records remained after cleaning. Check latitude, longitude, and created_datetime columns."
    except Exception as exc:
        load_error = str(exc)
else:
    load_error = "Dataset file not found. Place your CSV at data/parking_violations.csv or upload it from the left sidebar."

# Sidebar live status after data load
with st.sidebar:
    if df is not None and not df.empty:
        top_station = df["police_station"].mode().iloc[0] if "police_station" in df.columns and not df["police_station"].mode().empty else "—"
        top_violation = df["violation_type_primary"].mode().iloc[0] if "violation_type_primary" in df.columns and not df["violation_type_primary"].mode().empty else "—"
        peak_hour = int(df["hour"].mode().iloc[0]) if "hour" in df.columns and not df["hour"].mode().empty else 0
        st.markdown(
            f"""
            <div class="side-status">
              <b>✅ Dataset active</b>
              <div class="side-grid">
                <div class="side-mini"><b>{fmt_num(len(df))}</b><span>Records</span></div>
                <div class="side-mini"><b>{df['police_station'].nunique()}</b><span>Stations</span></div>
                <div class="side-mini"><b>{peak_hour}:00</b><span>Peak hour</span></div>
                <div class="side-mini"><b>{df['violation_type_primary'].nunique()}</b><span>Types</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Top station: {top_station}")
        st.caption(f"Top violation: {top_violation}")
    else:
        st.markdown(
            """
            <div class="side-status">
              <b>⚠️ Dataset not connected</b><br>
              Use the upload box or place the CSV at <b>data/parking_violations.csv</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )


top_status_bar(None if df is None or df.empty else len(df), str(csv_path))

# If data is missing, do not kill navigation. Show page-specific but useful screen.
if df is None or df.empty:
    page_header("Dataset connection", "Connect the police violation CSV", "The left command switches are active. Upload or copy the CSV once, and every page will load automatically.")
    st.markdown(
        f"""
        <div class="notice warn">
          <b>Current issue:</b> {load_error}<br>
          Expected path: <b>data/parking_violations.csv</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("📁", "CSV", "Required input")
    with c2:
        metric_card("🧭", page.split(" ", 1)[-1], "Selected module")
    with c3:
        metric_card("🚔", "Ready", "Police UI loaded")
    st.code('Copy-Item "C:\\Users\\HP\\Downloads\\jan to may police violation_anonymized791b166(1).csv" "data\\parking_violations.csv"', language="powershell")
    st.stop()

# Derived common values
peak_hour = int(df["hour"].mode().iloc[0]) if "hour" in df.columns and not df["hour"].mode().empty else 0
most_station = df["police_station"].mode().iloc[0] if not df["police_station"].mode().empty else "—"
most_violation = df["violation_type_primary"].mode().iloc[0] if not df["violation_type_primary"].mode().empty else "—"


# -----------------------------------------------------------------------------
# Shared filters and cached backend functions
# -----------------------------------------------------------------------------
def apply_tactical_filters(data: pd.DataFrame) -> pd.DataFrame:
    with st.expander("🔎 Tactical filters", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            station = st.multiselect("Police station", sorted(data["police_station"].dropna().unique()), placeholder="All stations")
        with c2:
            violation = st.multiselect("Violation type", sorted(data["violation_type_primary"].dropna().unique()), placeholder="All violations")
        with c3:
            vehicle = st.multiselect("Vehicle type", sorted(data["vehicle_type"].dropna().unique()), placeholder="All vehicles")
        with c4:
            hour_min, hour_max = st.slider("Hour window", 0, 23, (0, 23))
    out = data.copy()
    if station:
        out = out[out["police_station"].isin(station)]
    if violation:
        out = out[out["violation_type_primary"].isin(violation)]
    if vehicle:
        out = out[out["vehicle_type"].isin(vehicle)]
    out = out[(out["hour"] >= hour_min) & (out["hour"] <= hour_max)]
    return out


@st.cache_data(show_spinner="Detecting ranked hotspot grids…")
def cached_hotspots(data: pd.DataFrame, grid_size: float, min_points: int, top_n: int) -> pd.DataFrame:
    return detect_hotspots_grid(data, grid_size_deg=grid_size, min_points=min_points, top_n=top_n)


@st.cache_resource(show_spinner="Training XGBoost + SHAP + H3 future-hotspot model…")
def cached_ml(_data: pd.DataFrame, signature: str, h3_res: int, quantile: float, test_share: float):
    return train_hotspot_model(_data, h3_resolution=h3_res, hotspot_quantile=quantile, test_size=test_share)


@st.cache_data(show_spinner="Forecasting near-term hotspot pressure")
def cached_forecast(data: pd.DataFrame, grid_size: float, horizon_days: int, top_n: int) -> pd.DataFrame:
    return forecast_future_hotspots(data, grid_size_deg=grid_size, horizon_days=horizon_days, top_n=top_n)


def data_signature(data: pd.DataFrame) -> str:
    min_dt = data["created_datetime"].min() if "created_datetime" in data.columns else ""
    max_dt = data["created_datetime"].max() if "created_datetime" in data.columns else ""
    return f"{len(data)}-{min_dt}-{max_dt}"


# -----------------------------------------------------------------------------
# PAGE: COMMAND CENTER
# -----------------------------------------------------------------------------
if page == "🏛️ Police Control Room":
    st.markdown(
        f"""
        <div class="hero">
          <span class="eyebrow">👮‍♂️ Police + Traffic Control Prototype</span>
          <h1>police dashboard for illegal-parking control, road-risk mapping, and future hotspot prediction.</h1>
          <p>
            ParkIntel AI transforms real police parking violation records into a bright control-room experience with police visuals,
            traffic-light accents, road-mapping intelligence, station-wise load tracking, peak-hour insights, and genuine ML validation.
          </p>
          <div class="hero-row">
            <span class="pill">👮 Patrol intelligence</span>
            <span class="pill">🚦 Traffic-light risk cues</span>
            <span class="pill">🛣️ Road hotspot map</span>
            <span class="pill">🎯 Recall-aware hotspot validation</span>
          </div>
          <div class="road-strip"></div>
          <div class="traffic-row">
            <div class="traffic-card"><div class="traffic-light"><span class="red"></span><span class="amber"></span><span class="green"></span></div><b>Signal-style priority</b><small>Critical, high, medium, and low-risk zones are styled like real traffic alerts.</small></div>
            <div class="traffic-card"><div class="cop-emoji">👮‍♀️</div><b>Police-first UI</b><small>Built as a control room for traffic police, patrol supervisors, and city command teams.</small></div>
            <div class="traffic-card"><div class="cop-emoji">🚓</div><b>Actionable dispatch</b><small>Hotspots turn into patrol windows, towing actions, and station-level enforcement plans.</small></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("🚨", fmt_num(len(df)), "Total violations")
    with c2:
        metric_card("🚔", fmt_num(df["police_station"].nunique()), "Police stations")
    with c3:
        metric_card("🔥", most_station, "Most affected station")
    with c4:
        metric_card("🕔", f"{peak_hour}:00", "Peak violation hour")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        metric_card("🚦", fmt_num(df["violation_type_primary"].nunique()), "Violation types")
    with c6:
        metric_card("🚗", fmt_num(df["vehicle_type"].nunique()), "Vehicle types")
    with c7:
        metric_card("⚠️", most_violation, "Top violation")
    with c8:
        metric_card("📍", fmt_num(df["location"].nunique() if "location" in df.columns else 0), "Known locations")

    section_title("Police command workflow")
    st.markdown(
        """
        <div class="workflow-grid">
          <div class="workflow-step"><div class="step-no">01</div><b>Ingest</b><span>Load police violation CSV with time, location, station, vehicle, and violation type.</span></div>
          <div class="workflow-step"><div class="step-no">02</div><b>Map</b><span>Visualize illegal parking density and repeat traffic obstruction areas.</span></div>
          <div class="workflow-step"><div class="step-no">03</div><b>Dispatch</b><span>Rank hotspots and convert them into patrol windows and enforcement actions.</span></div>
          <div class="workflow-step"><div class="step-no">04</div><b>Validate</b><span>Train and test future hotspot prediction with transparent ML metrics.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="notice">
          <b>Accuracy note:</b> The Prediction Lab measures future illegal-parking hotspot prediction accuracy using time-based validation. It does not claim live traffic-congestion accuracy because live congestion labels are not present in the CSV.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.1, 1])
    with left:
        chart_card("Police station violation load", top_bar(df, "police_station", "Top stations by violation count", 12, "Blues"))
    with right:
        hourly = df.groupby("hour").size().reset_index(name="count")
        fig = px.bar(hourly, x="hour", y="count", color="count", color_continuous_scale="Reds", title="Hourly illegal parking pressure")
        for start, end in [(8, 10), (17, 20)]:
            fig.add_vrect(x0=start - 0.5, x1=end + 0.5, fillcolor="rgba(225,29,72,.10)", line_width=0)
        fig.update_layout(coloraxis_showscale=False)
        chart_card("Peak-hour enforcement demand", style_fig(fig))

    c1, c2 = st.columns(2)
    with c1:
        chart_card("Top violation categories", top_bar(df, "violation_type_primary", "Violation type ranking", 10, "Oranges"))
    with c2:
        vehicle = df.groupby("vehicle_type").size().nlargest(10).reset_index(name="count")
        fig = px.pie(vehicle, names="vehicle_type", values="count", hole=.45, title="Vehicle mix")
        fig.update_traces(textposition="inside", textinfo="percent+label")
        chart_card("Vehicle-type distribution", style_fig(fig))


# -----------------------------------------------------------------------------
# PAGE: HOTSPOT MAP
# -----------------------------------------------------------------------------
elif page == "🛣️ Hotspot Map":
    page_header("Road command map", "Citywide illegal-parking hotspot map", "Use this page to identify dense violation pockets, station jurisdictions, and road corridors that need enforcement.")
    fdf = apply_tactical_filters(df)
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("📍", fmt_num(len(fdf)), "Filtered records")
    with c2:
        metric_card("🚔", fmt_num(fdf["police_station"].nunique()), "Stations in view")
    with c3:
        metric_card("🚦", fmt_num(fdf["violation_type_primary"].nunique()), "Violation classes")

    if fdf.empty:
        st.warning("No records match the selected filters.")
    else:
        map_sample = fdf.sample(min(len(fdf), 75000), random_state=42)
        fig = px.density_mapbox(
            map_sample,
            lat="latitude",
            lon="longitude",
            radius=12,
            zoom=10.7,
            center={"lat": map_sample["latitude"].median(), "lon": map_sample["longitude"].median()},
            mapbox_style="carto-positron",
            color_continuous_scale="Turbo",
            title="Illegal parking density heatmap",
        )
        fig.update_layout(height=650, margin=dict(l=0, r=0, t=42, b=0))
        st.plotly_chart(fig, use_container_width=True)
        chart_card("Filtered police station ranking", top_bar(fdf, "police_station", "Stations inside selected view", 12, "Blues"))


# -----------------------------------------------------------------------------
# PAGE: HOTSPOT DETECTION
# -----------------------------------------------------------------------------
elif page == "🔥 Hotspot Detection":
    page_header("Hotspot intelligence", "Ranked illegal-parking hotspots by impact risk", "Grid-based detection turns raw violation points into patrol-ready hotspot zones with priority levels.")
    s1, s2, s3 = st.columns(3)
    with s1:
        detect_grid = st.slider("Hotspot grid size", 0.001, 0.005, 0.002, 0.0005)
    with s2:
        min_points = st.slider("Minimum violations per zone", 5, 100, 15)
    with s3:
        top_n = st.slider("Hotspots to show", 10, 120, 50)

    hotspots = cached_hotspots(df, detect_grid, min_points, top_n)
    if hotspots.empty:
        st.warning("No hotspots detected with current settings. Reduce minimum violations or increase grid size.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("🔥", fmt_num(len(hotspots)), "Detected hotspots")
        with c2:
            metric_card("🚨", fmt_num((hotspots["priority"] == "Critical").sum()), "Critical zones")
        with c3:
            metric_card("📊", f"{hotspots['impact_score'].max():.1f}", "Max impact score")
        with c4:
            metric_card("🚔", str(hotspots.iloc[0]["police_station"]), "Top hotspot station")

        fig = px.scatter_mapbox(
            hotspots,
            lat="center_lat",
            lon="center_lon",
            size="violation_count",
            color="impact_score",
            hover_name="location_name",
            hover_data=["rank", "police_station", "violation_count", "priority", "top_violation_type", "peak_hour"],
            color_continuous_scale="Turbo",
            zoom=10.7,
            center={"lat": hotspots["center_lat"].median(), "lon": hotspots["center_lon"].median()},
            mapbox_style="carto-positron",
            title="Priority hotspot command map",
        )
        fig.update_layout(height=620, margin=dict(l=0, r=0, t=42, b=0))
        st.plotly_chart(fig, use_container_width=True)

        section_title("Ranked hotspot table")
        show_cols = ["rank", "priority", "impact_score", "violation_count", "police_station", "location_name", "top_violation_type", "peak_hour", "peak_hour_pct", "junction_pct"]
        st.dataframe(hotspots[show_cols], use_container_width=True, hide_index=True)

        section_title("Explainable hotspot drivers")
        explanations = explain_hotspot_scores(hotspots, top_n=12)
        st.dataframe(explanations, use_container_width=True, hide_index=True)

        section_title("Next-period hotspot forecast")
        horizon = st.slider("Forecast horizon in days", 3, 21, 7)
        forecast = cached_forecast(df, detect_grid, horizon, top_n)
        if forecast.empty:
            st.info("Forecast needs valid dates, coordinates, and repeated grid history.")
        else:
            forecast_cols = [
                "rank", "forecast_priority", "forecast_risk_score", "forecast_violation_count",
                "trend_delta", "police_station", "location", "violation_type_primary",
                "forecast_start", "forecast_end",
            ]
            st.dataframe(forecast[[c for c in forecast_cols if c in forecast.columns]], use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# PAGE: TRAFFIC TRENDS
# -----------------------------------------------------------------------------
elif page == "🚥 Traffic Trends":
    page_header("Traffic pattern intelligence", "When road pressure from illegal parking increases", "This page helps traffic police plan patrol timing, peak-hour deployment, and station-level action.")
    fdf = apply_tactical_filters(df)
    c1, c2 = st.columns(2)
    with c1:
        hourly = fdf.groupby("hour").size().reset_index(name="count")
        fig = px.line(hourly, x="hour", y="count", markers=True, title="Violation trend by hour", color_discrete_sequence=["#0B4DBA"])
        for start, end in [(8, 10), (17, 20)]:
            fig.add_vrect(x0=start - .5, x1=end + .5, fillcolor="rgba(225,29,72,.10)", line_width=0)
        chart_card("Hourly enforcement demand", style_fig(fig))
    with c2:
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow = fdf.groupby("day_of_week").size().reset_index(name="count")
        dow["day_of_week"] = pd.Categorical(dow["day_of_week"], categories=days, ordered=True)
        dow = dow.sort_values("day_of_week")
        fig = px.bar(dow, x="day_of_week", y="count", color="count", color_continuous_scale="Blues", title="Violation load by weekday")
        fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-25)
        chart_card("Weekly traffic pressure", style_fig(fig))

    c3, c4 = st.columns(2)
    with c3:
        if "month" in fdf.columns:
            monthly = fdf.groupby("month").size().reset_index(name="count").sort_values("month")
            fig = px.area(monthly, x="month", y="count", markers=True, title="Month-on-month violation volume", color_discrete_sequence=["#0EA5E9"])
            chart_card("Monthly violation trend", style_fig(fig))
    with c4:
        chart_card("Vehicle obstruction mix", top_bar(fdf, "vehicle_type", "Top vehicle types", 10, "Greens"))


# -----------------------------------------------------------------------------
# PAGE: ENFORCEMENT DISPATCH
# -----------------------------------------------------------------------------
elif page == "🚓 Enforcement Dispatch":
    page_header("Enforcement dispatch", "Patrol-ready recommendations for traffic police", "This page converts hotspot intelligence into practical actions: patrol windows, towing priority, signage, and station responsibility.")
    hotspots = cached_hotspots(df, 0.002, 15, 50)
    recs = build_recommendations(hotspots)
    if recs.empty:
        st.warning("No recommendations available. Reduce hotspot thresholds or use full dataset.")
    else:
        critical = recs[recs["priority"].eq("Critical")]
        high = recs[recs["priority"].eq("High")]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("🚨", fmt_num(len(critical)), "Critical actions")
        with c2:
            metric_card("⚠️", fmt_num(len(high)), "High-priority actions")
        with c3:
            metric_card("🚔", fmt_num(recs["police_station"].nunique()), "Stations assigned")
        with c4:
            metric_card("📍", fmt_num(len(recs)), "Patrol zones")

        section_title("Top recommended police actions")
        for _, row in recs.head(7).iterrows():
            priority_class = str(row["priority"]).lower()
            st.markdown(
                f"""
                <div class="card priority-{priority_class}">
                  <h3>#{row['rank']} · {row['priority']} Priority · {row['police_station']}</h3>
                  <p><b>Location:</b> {row['location']}</p>
                  <p><b>Recommended patrol window:</b> {row['patrol_window']}</p>
                  <p><b>Actions:</b> {row['actions']}</p>
                  <p><b>Reason:</b> {row['full_recommendation']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        section_title("Export-ready enforcement table")
        st.dataframe(recs, use_container_width=True, hide_index=True)

        section_title("Station patrol route optimizer")
        route = build_patrol_routes(hotspots, max_stops_per_station=8)
        if route.empty:
            st.info("Route sequencing needs detected hotspots with station and coordinate data.")
        else:
            route_station = st.selectbox("Route police station", sorted(route["police_station"].dropna().astype(str).unique()))
            station_route = route[route["police_station"].astype(str).eq(route_station)]
            route_cols = [
                "stop", "priority", "location", "impact_score", "violation_count",
                "peak_hour", "km_from_previous", "recommended_dwell_minutes",
            ]
            st.dataframe(station_route[route_cols], use_container_width=True, hide_index=True)
            fig = px.line_mapbox(
                station_route,
                lat="center_lat",
                lon="center_lon",
                hover_name="location",
                hover_data=["stop", "priority", "impact_score", "recommended_dwell_minutes"],
                zoom=11,
                center={"lat": station_route["center_lat"].median(), "lon": station_route["center_lon"].median()},
                mapbox_style="carto-positron",
                title=f"Patrol sequence for {route_station}",
            )
            fig.update_traces(mode="lines+markers", marker=dict(size=12))
            fig.update_layout(height=520, margin=dict(l=0, r=0, t=42, b=0))
            st.plotly_chart(fig, use_container_width=True)
        st.download_button("⬇️ Download enforcement plan CSV", data=recs.to_csv(index=False).encode("utf-8"), file_name="parkintel_enforcement_plan.csv", mime="text/csv", use_container_width=True)


# -----------------------------------------------------------------------------
# PAGE: PREDICTION LAB
# -----------------------------------------------------------------------------
elif page == "🎯 Prediction Lab":
    page_header("XGBoost prediction lab", "Future illegal-parking hotspot prediction", "The backend uses XGBoost, H3 geospatial cells, repeat-offender scoring, and SHAP explainability with time-based validation.")
    st.markdown(
        """
        <div class="notice warn">
          <b>Transparent claim:</b> The validation metrics are for future illegal-parking critical hotspot prediction. They are not live traffic-congestion accuracy. This page reports XGBoost metrics, H3 coverage, SHAP drivers, repeat scoring, baseline, precision, recall, F1, ROC-AUC, and Precision@K.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_train, col_note = st.columns([.35, .65])
    with col_train:
        retrain = st.button("🚀 Retrain genuine model now", use_container_width=True)
    with col_note:
        st.caption("Click retrain to generate XGBoost metrics, SHAP explanations, H3 hotspot cells, and repeat-offender scoring on the connected CSV.")

    result = None
    metrics = None
    preds = pd.DataFrame()
    shap_df = pd.DataFrame()
    repeat_df = pd.DataFrame()

    if retrain or load_metrics_from_disk() is None:
        try:
            st.cache_resource.clear()
            result = cached_ml(df, data_signature(df), h3_resolution, hotspot_quantile, test_size)
            metrics = result.metrics
            preds = result.predictions
            shap_df = result.shap_summary
            repeat_df = result.repeat_scores
        except Exception as exc:
            st.error(f"Model training could not complete: {exc}")
            st.info("Use Full dataset. Very small samples may not contain enough repeated hotspot history for a time-based split.")
            st.stop()
    else:
        metrics = load_metrics_from_disk()
        preds = load_predictions_from_disk()
        shap_df = load_shap_from_disk()
        repeat_df = load_repeat_scores_from_disk()

    if not metrics:
        st.error("No model metrics are available.")
        st.stop()

    claim_ready = float(metrics.get("recall", 0)) >= float(metrics.get("min_recall_setting", 0.55))
    if claim_ready:
        st.markdown(f'<div class="notice good">✅ <b>Recall target passed:</b> Validation recall is <b>{pct(metrics.get("recall"))}</b> for future illegal-parking hotspot prediction.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="notice danger">⚠️ Current recall is <b>{pct(metrics.get("recall"))}</b>. Increase data coverage or lower the recall target before operational deployment.</div>', unsafe_allow_html=True)

    x1, x2, x3, x4 = st.columns(4)
    with x1:
        metric_card("⚡", "XGBoost" if metrics.get("xgboost_enabled") else "Fallback", "ML algorithm")
    with x2:
        metric_card("🧩", fmt_num(metrics.get("h3_cell_count", 0)), f"H3 cells · res {metrics.get('h3_resolution', '—')}")
    with x3:
        metric_card("🧠", "Enabled" if metrics.get("shap_enabled") else "Fallback", "SHAP explainability")
    with x4:
        metric_card("🔁", "Enabled", "Repeat scoring")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("🎯", pct(metrics.get("accuracy")), "Validation accuracy")
    with c2:
        metric_card("✅", pct(metrics.get("precision")), "Precision")
    with c3:
        metric_card("📡", pct(metrics.get("roc_auc")), "ROC-AUC")
    with c4:
        metric_card("🏁", pct(metrics.get("majority_baseline_accuracy")), "Baseline accuracy")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        metric_card("🔁", pct(metrics.get("recall")), "Recall")
    with c6:
        metric_card("📊", pct(metrics.get("f1")), "F1-score")
    with c7:
        metric_card("🚔", pct(metrics.get("precision_at_10")), "Precision@10")
    with c8:
        metric_card("🧭", pct(metrics.get("precision_at_50")), "Precision@50")

    c9, c10 = st.columns(2)
    with c9:
        metric_card("F2", pct(metrics.get("f2")), "Recall-weighted F2")
    with c10:
        metric_card("THR", f"{float(metrics.get('decision_threshold', 0)):.2f}", "Decision threshold")

    st.markdown(
        f"""
        <div class="card">
          <h3>Validation details</h3>
          <p><b>Selected model:</b> {metrics.get('model_name', '—')}</p>
          <p><b>Geospatial layer:</b> H3 indexing at resolution {metrics.get('h3_resolution', '—')} across {fmt_num(metrics.get('h3_cell_count', 0))} cells · <b>Repeat scoring:</b> {metrics.get('repeat_scoring_mode', 'enabled')}</p>
          <p><b>Target:</b> {metrics.get('target_explanation', 'Future illegal-parking hotspot risk')}</p>
          <p><b>Train period:</b> {metrics.get('date_range_train', '—')} · <b>Test period:</b> {metrics.get('date_range_test', '—')}</p>
          <p><b>Train rows:</b> {fmt_num(metrics.get('train_rows', 0))} · <b>Test rows:</b> {fmt_num(metrics.get('test_rows', 0))} · <b>Feature rows:</b> {fmt_num(metrics.get('feature_rows_total', 0))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([.9, 1.1])
    with left:
        cm = np.array(metrics.get("confusion_matrix", [[0, 0], [0, 0]]))
        cm_df = pd.DataFrame(cm, index=["Actual lower risk", "Actual hotspot"], columns=["Pred lower risk", "Pred hotspot"])
        fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues", title="Confusion matrix")
        st.plotly_chart(style_fig(fig, height=420), use_container_width=True)
    with right:
        roc = pd.DataFrame(metrics.get("roc_curve", []))
        if not roc.empty and {"fpr", "tpr"}.issubset(roc.columns):
            fig = px.line(roc, x="fpr", y="tpr", title="ROC curve", labels={"fpr": "False Positive Rate", "tpr": "True Positive Rate"})
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#94A3B8"))
            st.plotly_chart(style_fig(fig, height=420), use_container_width=True)
        else:
            candidates = pd.DataFrame(metrics.get("candidate_models", {})).T.reset_index().rename(columns={"index": "Model"})
            st.dataframe(candidates, use_container_width=True, hide_index=True)

    section_title("Explainable AI feature drivers")
    importance = pd.DataFrame(metrics.get("feature_importance", []))
    if importance.empty:
        st.info("Feature importance will appear after retraining with the ParkIntel AI 2.0 model pipeline.")
    else:
        fig = px.bar(
            importance.head(15),
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Blues",
            title="Top model drivers for future hotspot risk",
        )
        fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, height=470), use_container_width=True)
        st.dataframe(importance, use_container_width=True, hide_index=True)


    section_title("SHAP explainability: top risk drivers")
    if not shap_df.empty:
        top_shap = shap_df.head(15).copy()
        fig = px.bar(top_shap.sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature", orientation="h",
                     title="Top XGBoost drivers by mean absolute SHAP value",
                     color="mean_abs_shap", color_continuous_scale="Blues")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, height=460), use_container_width=True)
        st.dataframe(top_shap, use_container_width=True, hide_index=True)
    else:
        st.info("SHAP summary will appear after retraining or when outputs/shap_summary.csv is available.")

    section_title("Repeat-offender / repeat-pattern scoring")
    if not repeat_df.empty:
        repeat_cols = [c for c in ["rank", "repeat_count", "repeat_offender_score", "police_station", "location", "vehicle_type", "violation_type_primary", "scoring_mode", "repeat_key_fields"] if c in repeat_df.columns]
        st.dataframe(repeat_df.head(30)[repeat_cols], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download repeat-offender scores CSV", data=repeat_df.to_csv(index=False).encode("utf-8"), file_name="parkintel_repeat_offender_scores.csv", mime="text/csv", use_container_width=True)
    else:
        st.info("Repeat-offender scoring table will appear after retraining or when outputs/repeat_offender_scores.csv is available.")

    section_title("Top predicted future critical hotspots")
    if not preds.empty:
        show_cols = [c for c in ["rank", "prediction_label", "risk_score", "police_station", "location", "violation_type_primary", "vehicle_type", "current_violation_count", "future_violation_count", "period", "future_period"] if c in preds.columns]
        st.dataframe(preds.head(35)[show_cols], use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download predicted hotspots CSV", data=preds.to_csv(index=False).encode("utf-8"), file_name="parkintel_predicted_hotspots.csv", mime="text/csv", use_container_width=True)
    else:
        st.info("Prediction table will appear after retraining or when predicted_hotspots.csv is available in outputs.")



# -----------------------------------------------------------------------------
# PAGE: EXPLAINABILITY & H3
# -----------------------------------------------------------------------------
elif page == "🧠 Explainability & H3":
    page_header("Explainability and geospatial intelligence", "SHAP, H3 cells, and repeat-offender scoring", "This page explains why the model predicts a hotspot and how police teams can use H3 cells and repeat-pattern scores for action.")
    metrics = load_metrics_from_disk() or {}
    shap_df = load_shap_from_disk()
    repeat_df = load_repeat_scores_from_disk()
    preds = load_predictions_from_disk()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("⚡", metrics.get("algorithm_family", "XGBoost"), "Model family")
    with c2:
        metric_card("🧩", fmt_num(metrics.get("h3_cell_count", 0)), "H3 indexed cells")
    with c3:
        metric_card("🧠", "SHAP" if not shap_df.empty else "Pending", "Explainability")
    with c4:
        metric_card("🔁", "Ready" if not repeat_df.empty else "Pending", "Repeat scoring")

    st.markdown(
        """
        <div class="notice">
          <b>What changed in ParkIntel AI 2.0:</b> The backend now uses XGBoost for prediction, H3 hexagonal geospatial indexing for road-area cells, SHAP for feature explanations, and repeat-offender / repeat-pattern scoring to identify recurring illegal-parking behavior.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.05, .95])
    with left:
        if not shap_df.empty:
            fig = px.bar(shap_df.head(20).sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature",
                         orientation="h", color="mean_abs_shap", color_continuous_scale="Turbo",
                         title="SHAP feature importance")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig, height=520), use_container_width=True)
        else:
            st.info("Open Prediction Lab and click retrain to generate SHAP explanations.")
    with right:
        if not repeat_df.empty:
            show_cols = [c for c in ["rank", "repeat_count", "repeat_offender_score", "police_station", "location", "vehicle_type", "violation_type_primary"] if c in repeat_df.columns]
            st.dataframe(repeat_df.head(18)[show_cols], use_container_width=True, hide_index=True)
        else:
            st.info("Repeat scoring appears after retraining.")

    section_title("H3 hotspot prediction cells")
    if not preds.empty and {"h3_center_lat", "h3_center_lon", "risk_score"}.issubset(preds.columns):
        top_cells = preds.head(300).copy()
        fig = px.scatter_mapbox(
            top_cells,
            lat="h3_center_lat",
            lon="h3_center_lon",
            size="risk_score",
            color="risk_score",
            hover_name="h3_cell",
            hover_data=[c for c in ["police_station", "location", "prediction_label", "current_violation_count", "future_violation_count", "repeat_offender_score_max"] if c in top_cells.columns],
            color_continuous_scale="Turbo",
            zoom=10.7,
            center={"lat": top_cells["h3_center_lat"].median(), "lon": top_cells["h3_center_lon"].median()},
            mapbox_style="carto-positron",
            title="Top H3 cells by predicted future hotspot risk",
        )
        fig.update_layout(height=610, margin=dict(l=0, r=0, t=42, b=0))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("H3 prediction map appears after Prediction Lab metrics are generated.")

# -----------------------------------------------------------------------------
# PAGE: SUBMISSION REPORT
# -----------------------------------------------------------------------------
elif page == "🧾 Submission Brief":
    page_header("Final submission brief", "Selection-ready project explanation", "Use this page during demo, viva, or judging to explain the prototype clearly.")

    st.markdown(
        """
        <div class="card">
          <h3>Project statement</h3>
          <p><b>ParkIntel AI</b> is a police and traffic enforcement intelligence system that uses real parking violation data to identify illegal-parking hotspots, estimate traffic-impact risk, recommend patrol actions, and validate future hotspot prediction using machine learning.</p>
        </div>
        <div class="card">
          <h3>What problem it solves</h3>
          <p>Traffic teams can quickly identify where illegal parking repeatedly occurs, when enforcement is most needed, which police station zones are overloaded, and which areas should receive towing, signage, barricades, or peak-hour patrols.</p>
        </div>
        <div class="card">
          <h3>Genuine accuracy claim</h3>
          <p>The Prediction Lab uses time-based validation: older records are used for training and newer records are used for testing. The reported accuracy is calculated by the XGBoost pipeline. It measures future illegal-parking hotspot prediction, not live traffic congestion accuracy.</p>
        </div>
        <div class="card">
          <h3>ParkIntel AI 2.0 upgrades</h3>
          <p><b>XGBoost</b> replaces Random Forest for prediction, <b>SHAP</b> explains model decisions, <b>H3</b> creates geospatial road-area cells, and <b>repeat-offender scoring</b> identifies recurring violation patterns.</p>
        </div>
        <div class="card">
          <h3>Recommended demo flow</h3>
          <p><b>Police Control Room → Hotspot Map → Hotspot Detection → Enforcement Dispatch → Prediction Lab → Submission Brief</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.code(
        "ParkIntel AI helps police and traffic departments convert parking violation data into hotspot intelligence, enforcement priorities, and future illegal-parking hotspot prediction with genuine ML validation.",
        language="text",
    )
