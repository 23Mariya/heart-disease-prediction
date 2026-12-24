"""
app.py
──────
Heart Disease Prediction — Streamlit Clinical Interface.

Run ONLY after training:
    python train_model.py
    streamlit run app.py
"""

import logging
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")   # Must be set before importing pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from config import (
    FEATURE_COLS, FEATURE_LABELS,
    SEX_MAP, CP_MAP, FBS_MAP, RESTECG_MAP, EXANG_MAP, SLOPE_MAP,
    RISK_LOW_THRESHOLD, RISK_HIGH_THRESHOLD,
    MODEL_FILE, SCALER_FILE, FEATURE_NAMES_FILE, METRICS_FILE,
)
from utils.chunker import scale_single_patient
from utils.embedder import compute_patient_shap
from utils.retriever import load_artifacts, artifacts_exist
from utils.validator import validate_patient_input

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CardioSense AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  GLOBAL CSS  — deep-red clinical aesthetic with card layouts
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap');

/* ── Reset & base ────────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0a0c0f !important;
    font-family: 'DM Sans', sans-serif;
    color: #e8eaf0;
}

/* ── Hide default Streamlit chrome ───────────────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(175deg, #12060a 0%, #1a0c12 60%, #0e0e14 100%) !important;
    border-right: 1px solid rgba(200, 40, 60, 0.18);
}
[data-testid="stSidebar"] * { color: #e8eaf0 !important; }
[data-testid="stSidebar"] .stSelectbox > div > div,
[data-testid="stSidebar"] .stNumberInput > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(200, 40, 60, 0.3) !important;
    border-radius: 8px !important;
    color: #e8eaf0 !important;
}

/* ── Main area background ────────────────────────────────────────────────── */
[data-testid="stMain"] {
    background: transparent !important;
}
.block-container {
    padding: 2rem 2.5rem 4rem !important;
    max-width: 1280px !important;
}

/* ── Hero banner ─────────────────────────────────────────────────────────── */
.hero {
    background: linear-gradient(135deg, #1a0610 0%, #2d0a18 40%, #130a1e 100%);
    border: 1px solid rgba(220, 50, 80, 0.25);
    border-radius: 20px;
    padding: 2.8rem 3rem 2.4rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 280px; height: 280px;
    background: radial-gradient(circle, rgba(220,50,80,0.18) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ff4d6d, #ff8fa3, #c9184a);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.4rem;
    letter-spacing: -0.5px;
}
.hero-sub {
    font-size: 1.05rem;
    color: #a0a8c0;
    font-weight: 300;
    max-width: 620px;
}
.hero-badge {
    display: inline-block;
    background: rgba(220,50,80,0.15);
    border: 1px solid rgba(220,50,80,0.4);
    color: #ff6b6b;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 1rem;
}

/* ── Section headings ────────────────────────────────────────────────────── */
.section-heading {
    font-family: 'Syne', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #f0f2ff;
    border-left: 3px solid #c9184a;
    padding-left: 0.75rem;
    margin: 1.8rem 0 1.2rem;
}

/* ── Metric cards ────────────────────────────────────────────────────────── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: linear-gradient(135deg, #14101a, #1e101a);
    border: 1px solid rgba(200,40,60,0.2);
    border-radius: 14px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    border-color: rgba(200,40,60,0.5);
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #ff6b6b;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.metric-label {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #7880a0;
}

/* ── Result panel ────────────────────────────────────────────────────────── */
.result-low {
    background: linear-gradient(135deg, #061810, #0a2416);
    border: 1.5px solid rgba(52, 199, 89, 0.4);
    border-radius: 18px;
    padding: 2rem 2.5rem;
    text-align: center;
}
.result-medium {
    background: linear-gradient(135deg, #1a1406, #261e08);
    border: 1.5px solid rgba(255, 184, 0, 0.4);
    border-radius: 18px;
    padding: 2rem 2.5rem;
    text-align: center;
}
.result-high {
    background: linear-gradient(135deg, #1a0610, #2d0a18);
    border: 1.5px solid rgba(220, 50, 80, 0.5);
    border-radius: 18px;
    padding: 2rem 2.5rem;
    text-align: center;
}
.result-percentage {
    font-family: 'Syne', sans-serif;
    font-size: 4.5rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.result-risk-label {
    font-family: 'Syne', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}
.result-guidance {
    font-size: 0.9rem;
    color: #a0a8c0;
    max-width: 400px;
    margin: 0 auto;
}

/* ── Feature input card ──────────────────────────────────────────────────── */
.input-card {
    background: linear-gradient(135deg, #10090f, #160c14);
    border: 1px solid rgba(200,40,60,0.15);
    border-radius: 16px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1rem;
}
.input-card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    color: #ff6b6b;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 1rem;
}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #c9184a, #e63950) !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 1px !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    width: 100% !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 20px rgba(200,24,74,0.35) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #e63950, #ff4d6d) !important;
    box-shadow: 0 6px 28px rgba(200,24,74,0.55) !important;
    transform: translateY(-1px) !important;
}

/* ── Selectbox & inputs ──────────────────────────────────────────────────── */
.stSelectbox > div > div,
.stNumberInput > div > div > input {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(200,40,60,0.25) !important;
    border-radius: 10px !important;
    color: #e8eaf0 !important;
}
.stSelectbox > label, .stNumberInput > label,
.stSlider > label { color: #b0b8d0 !important; font-size: 0.88rem !important; }

/* ── Tabs ────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 12px !important;
    border: 1px solid rgba(200,40,60,0.15) !important;
    padding: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    color: #7880a0 !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(200,24,74,0.2) !important;
    color: #ff6b6b !important;
}

/* ── Spinner ─────────────────────────────────────────────────────────────── */
.stSpinner > div { border-top-color: #c9184a !important; }

/* ── Expander ────────────────────────────────────────────────────────────── */
.streamlit-expanderHeader {
    background: rgba(200,24,74,0.08) !important;
    border: 1px solid rgba(200,40,60,0.2) !important;
    border-radius: 10px !important;
    color: #e8eaf0 !important;
    font-weight: 600 !important;
}

/* ── Divider ─────────────────────────────────────────────────────────────── */
hr { border-color: rgba(200,40,60,0.2) !important; }

/* ── Sidebar section labels ──────────────────────────────────────────────── */
.sidebar-section {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: #c9184a !important;
    margin: 1.4rem 0 0.6rem;
    padding-bottom: 4px;
    border-bottom: 1px solid rgba(200,40,60,0.25);
}

/* ── Alert boxes ─────────────────────────────────────────────────────────── */
.stAlert { border-radius: 12px !important; }

/* ── Download button ─────────────────────────────────────────────────────── */
.stDownloadButton > button {
    background: rgba(200,24,74,0.12) !important;
    border: 1px solid rgba(200,24,74,0.4) !important;
    color: #ff6b6b !important;
    font-family: 'DM Sans', sans-serif !important;
    border-radius: 10px !important;
    width: 100% !important;
}
.stDownloadButton > button:hover {
    background: rgba(200,24,74,0.22) !important;
}

/* ── Responsive ──────────────────────────────────────────────────────────── */
@media (max-width: 900px) {
    .metric-grid { grid-template-columns: repeat(2, 1fr); }
    .hero-title { font-size: 1.8rem; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  CACHED RESOURCE LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_cached_artifacts():
    return load_artifacts()


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def _risk_category(prob: float) -> tuple[str, str, str]:
    if prob < RISK_LOW_THRESHOLD:
        return (
            "LOW RISK", "#34c759",
            "Your clinical indicators are within normal range. "
            "Maintain a healthy lifestyle, balanced diet, and regular check-ups.",
        )
    elif prob < RISK_HIGH_THRESHOLD:
        return (
            "MODERATE RISK", "#ffb800",
            "Some indicators warrant attention. Consult your cardiologist "
            "for a comprehensive evaluation and lifestyle adjustments.",
        )
    else:
        return (
            "HIGH RISK", "#ff3b30",
            "Significant cardiovascular risk detected. Seek immediate "
            "medical consultation. Further diagnostic tests are strongly advised.",
        )


def _gauge_figure(prob: float, colour: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 44, "color": colour,
                                        "family": "Syne, sans-serif"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#3a3d50",
                "tickfont": {"color": "#7880a0", "size": 11},
            },
            "bar": {"color": colour, "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  35], "color": "rgba(52,199,89,0.15)"},
                {"range": [35, 65], "color": "rgba(255,184,0,0.15)"},
                {"range": [65,100], "color": "rgba(255,59,48,0.15)"},
            ],
            "threshold": {
                "line": {"color": colour, "width": 4},
                "thickness": 0.75,
                "value": round(prob * 100, 1),
            },
        },
    ))
    fig.update_layout(
        margin=dict(t=30, b=10, l=30, r=30),
        height=240,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e8eaf0"},
    )
    return fig


def _shap_waterfall_fig(shap_exp, feature_names: list[str]) -> plt.Figure | None:
    try:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        fig.patch.set_facecolor("#12060a")
        ax.set_facecolor("#12060a")

        # ── FIX: select class-1 (heart disease) column from multi-output SHAP ──
        shap.plots.waterfall(shap_exp[:, 1][0], show=False)

        fig = plt.gcf()
        fig.patch.set_facecolor("#12060a")
        for a in fig.axes:
            a.set_facecolor("#12060a")
            a.tick_params(colors="#a0a8c0")
            a.spines["bottom"].set_color("#3a3d50")
            a.spines["left"].set_color("#3a3d50")
        return fig
    except Exception as exc:
        logger.warning("SHAP waterfall render failed: %s", exc)
        return None


def _generate_report(patient: dict, prob: float, category: str, metrics: dict) -> str:
    lines = [
        "═" * 58,
        "  CardioSense AI — Heart Disease Risk Report",
        "═" * 58,
        "",
        f"  Risk Probability : {prob * 100:.1f}%",
        f"  Risk Category    : {category}",
        "",
        "  ── Patient Features ──────────────────────────────────",
    ]
    for col in FEATURE_COLS:
        label = FEATURE_LABELS.get(col, col)
        lines.append(f"  {label:<38} {patient.get(col, 'N/A')}")
    lines += [
        "",
        "  ── Model Information ─────────────────────────────────",
        f"  Algorithm        : {metrics.get('best_model', 'N/A')}",
        f"  Test ROC-AUC     : {metrics.get('roc_auc', 'N/A')}",
        f"  Test Accuracy    : {metrics.get('accuracy', 'N/A')}",
        f"  F1 Score         : {metrics.get('f1_score', 'N/A')}",
        "",
        "  DISCLAIMER: This tool is for research/educational",
        "  purposes only. It is NOT a substitute for clinical",
        "  diagnosis by a qualified medical professional.",
        "═" * 58,
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar() -> dict[str, float] | None:
    with st.sidebar:
        st.markdown('<p class="sidebar-section">🩺 Patient Assessment</p>',
                    unsafe_allow_html=True)
        st.markdown(
            "Enter all clinical measurements below to compute the "
            "cardiovascular risk score."
        )

        st.markdown('<p class="sidebar-section">Demographics</p>', unsafe_allow_html=True)
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=55, step=1)
        sex_label = st.selectbox("Sex", list(SEX_MAP.values()))
        sex = [k for k, v in SEX_MAP.items() if v == sex_label][0]

        st.markdown('<p class="sidebar-section">Symptoms</p>', unsafe_allow_html=True)
        cp_label  = st.selectbox("Chest Pain Type", list(CP_MAP.values()))
        cp        = [k for k, v in CP_MAP.items() if v == cp_label][0]
        exang_label = st.selectbox("Exercise-Induced Angina", list(EXANG_MAP.values()))
        exang     = [k for k, v in EXANG_MAP.items() if v == exang_label][0]

        st.markdown('<p class="sidebar-section">Vitals & Labs</p>', unsafe_allow_html=True)
        trestbps = st.number_input("Resting BP (mm Hg)", min_value=50, max_value=250, value=130, step=1)
        chol     = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=240, step=1)
        thalach  = st.number_input("Max Heart Rate (bpm)", min_value=50, max_value=250, value=150, step=1)
        fbs_label = st.selectbox("Fasting Blood Sugar", list(FBS_MAP.values()))
        fbs       = [k for k, v in FBS_MAP.items() if v == fbs_label][0]

        st.markdown('<p class="sidebar-section">ECG & Stress Test</p>', unsafe_allow_html=True)
        restecg_label = st.selectbox("Resting ECG Results", list(RESTECG_MAP.values()))
        restecg  = [k for k, v in RESTECG_MAP.items() if v == restecg_label][0]
        oldpeak  = st.number_input("ST Depression (Oldpeak)", min_value=0.0,
                                    max_value=10.0, value=1.0, step=0.1, format="%.1f")
        slope_label = st.selectbox("Slope of Peak ST Segment", list(SLOPE_MAP.values()))
        slope    = [k for k, v in SLOPE_MAP.items() if v == slope_label][0]

        st.markdown("---")
        submitted = st.button("⚡ Analyse Risk", use_container_width=True)

        if submitted:
            return {
                "age": float(age), "sex": float(sex),
                "cp": float(cp),   "trestbps": float(trestbps),
                "chol": float(chol), "fbs": float(fbs),
                "restecg": float(restecg), "thalach": float(thalach),
                "exang": float(exang), "oldpeak": float(oldpeak),
                "slope": float(slope),
            }

        st.markdown("---")
        st.caption(
            "⚠️ **Research tool only.** Not a substitute for professional "
            "medical advice, diagnosis, or treatment."
        )
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────────────
def render_hero() -> None:
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">❤ Cardiovascular AI · Clinical Decision Support</div>
        <div class="hero-title">CardioSense AI</div>
        <div class="hero-sub">
            An interpretable machine-learning system for early-stage heart disease risk
            stratification. Enter patient clinical data in the sidebar and receive a
            calibrated risk probability with SHAP-driven explanations.
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_model_metrics(metrics: dict) -> None:
    st.markdown('<p class="section-heading">Model Performance</p>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-value">{metrics.get('roc_auc', '—')}</div>
            <div class="metric-label">ROC-AUC Score</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{metrics.get('accuracy', '—')}</div>
            <div class="metric-label">Test Accuracy</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{metrics.get('f1_score', '—')}</div>
            <div class="metric-label">F1 Score</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{metrics.get('brier_score', '—')}</div>
            <div class="metric-label">Brier Score</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.caption(
        f"Best model: **{metrics.get('best_model', 'N/A')}** · "
        f"Trained on Cleveland Heart Disease Dataset · "
        f"10-fold stratified CV + SMOTE balancing + Platt calibration"
    )


def render_cv_results(metrics: dict) -> None:
    cv_data = metrics.get("cv_roc_auc", {})
    if not cv_data:
        return
    best = metrics.get("best_model", "")
    rows = []
    for name, auc in sorted(cv_data.items(), key=lambda x: -x[1]):
        star = " ✦" if name == best else ""
        rows.append({"Model": name + star, "CV ROC-AUC": f"{auc:.4f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render_prediction_result(
    prob: float,
    patient: dict,
    model,
    scaler,
    X_train: np.ndarray,
    feature_names: list[str],
    metrics: dict,
) -> None:
    category, colour, guidance = _risk_category(prob)

    css_cls = {
        "LOW RISK": "result-low",
        "MODERATE RISK": "result-medium",
        "HIGH RISK": "result-high",
    }[category]

    col_gauge, col_result = st.columns([1, 1.4], gap="large")

    with col_gauge:
        fig = _gauge_figure(prob, colour)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_result:
        st.markdown(f"""
        <div class="{css_cls}">
            <div class="result-percentage" style="color:{colour};">
                {prob * 100:.1f}%
            </div>
            <div class="result-risk-label" style="color:{colour};">
                {category}
            </div>
            <div class="result-guidance">{guidance}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    with st.expander("📋 Patient Feature Summary", expanded=False):
        summary_rows = []
        for col in FEATURE_COLS:
            summary_rows.append({
                "Feature": FEATURE_LABELS.get(col, col),
                "Value": patient.get(col, "—"),
            })
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

    st.markdown('<p class="section-heading">🔍 SHAP Explanation</p>', unsafe_allow_html=True)
    st.caption(
        "SHAP (SHapley Additive exPlanations) shows which features pushed "
        "the prediction higher (red) or lower (blue) for this specific patient."
    )

    with st.spinner("Computing SHAP values…"):
        patient_arr = scale_single_patient(patient, scaler)
        shap_exp    = compute_patient_shap(model, patient_arr, X_train)

    if shap_exp is not None:
        fig_shap = _shap_waterfall_fig(shap_exp, feature_names)
        if fig_shap:
            st.pyplot(fig_shap, use_container_width=True)
            plt.close(fig_shap)
        else:
            _render_shap_fallback(shap_exp, feature_names)
    else:
        st.info("SHAP explanation could not be computed for this model type.")

    report_txt = _generate_report(patient, prob, category, metrics)
    st.download_button(
        label="⬇️  Download Clinical Report (.txt)",
        data=report_txt,
        file_name="cardiosense_report.txt",
        mime="text/plain",
    )


def _render_shap_fallback(shap_exp, feature_names: list[str]) -> None:
    try:
        vals = shap_exp.values[0]
        if hasattr(vals, "__len__") and len(vals.shape) > 1:
            vals = vals[:, 1]
        labels  = FEATURE_LABELS
        names   = [labels.get(f, f) for f in feature_names]
        colours = ["#ff3b30" if v > 0 else "#007aff" for v in vals]

        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#12060a")
        ax.set_facecolor("#12060a")
        ax.barh(names, vals, color=colours)
        ax.axvline(0, color="#3a3d50", linewidth=1)
        ax.set_xlabel("SHAP value", color="#a0a8c0")
        ax.tick_params(colors="#a0a8c0")
        ax.spines["bottom"].set_color("#3a3d50")
        ax.spines["left"].set_color("#3a3d50")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except Exception as exc:
        logger.warning("SHAP fallback render failed: %s", exc)
        st.warning("Could not render SHAP chart.")


# ─────────────────────────────────────────────────────────────────────────────
#  APP ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:     
    render_hero()

    if not artifacts_exist():
        st.error(
            "⚠️ Model artifacts not found. Please run the training script first:\n\n"
            "```\npython train_model.py\n```"
        )
        st.stop()

    with st.spinner("Loading model…"):
        try:
            model, scaler, feature_names, metrics = _load_cached_artifacts()
        except (FileNotFoundError, RuntimeError) as exc:
            st.error(f"❌ Failed to load model: {exc}")
            st.stop()

    @st.cache_data(show_spinner=False)
    def _get_X_train() -> np.ndarray:
        from utils.document_loader import load_data
        from utils.chunker import preprocess
        df = load_data()
        X_tr, _, _, _, _ = preprocess(df)
        return X_tr

    try:
        X_train_bg = _get_X_train()
    except Exception:
        X_train_bg = np.zeros((50, len(feature_names)))

    patient_input = render_sidebar()

    tab_predict, tab_model, tab_about = st.tabs(
        ["🫀 Risk Prediction", "📊 Model Insights", "ℹ️ About"]
    )

    with tab_predict:
        if patient_input is None:
            st.markdown('<p class="section-heading">Ready for Assessment</p>',
                        unsafe_allow_html=True)
            st.info(
                "👈 Fill in the patient's clinical data in the **sidebar** "
                "and click **Analyse Risk** to see the prediction."
            )
            render_model_metrics(metrics)
        else:
            validation = validate_patient_input(patient_input)
            if not validation.valid:
                for err in validation.errors:
                    st.error(f"❌ {err}")
            else:
                with st.spinner("Analysing cardiovascular risk…"):
                    try:
                        patient_arr = scale_single_patient(patient_input, scaler)
                        prob = float(model.predict_proba(patient_arr)[0][1])
                    except Exception as exc:
                        st.error(f"❌ Prediction error: {exc}")
                        logger.exception("Prediction failed.")
                        st.stop()

                render_prediction_result(
                    prob, patient_input, model, scaler,
                    X_train_bg, feature_names, metrics,
                )
                render_model_metrics(metrics)

    with tab_model:
        st.markdown('<p class="section-heading">Cross-Validation Results</p>',
                    unsafe_allow_html=True)
        st.caption("10-fold stratified CV ROC-AUC — higher is better.")
        render_cv_results(metrics)

        st.markdown('<p class="section-heading">Classification Report</p>',
                    unsafe_allow_html=True)
        report_str = metrics.get("classification_report", "N/A")
        st.code(report_str, language="text")

        st.markdown('<p class="section-heading">Confusion Matrix</p>',
                    unsafe_allow_html=True)
        cm = metrics.get("confusion_matrix")
        if cm:
            _render_confusion_matrix(cm)

    with tab_about:
        _render_about()


def _render_confusion_matrix(cm: list[list[int]]) -> None:
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=["Predicted No Disease", "Predicted Disease"],
        y=["Actual No Disease",    "Actual Disease"],
        colorscale=[[0, "#12060a"], [1, "#c9184a"]],
        text=[[str(v) for v in row] for row in cm],
        texttemplate="%{text}",
        showscale=False,
        textfont={"size": 22, "color": "#ffffff", "family": "Syne"},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e8eaf0"},
        margin=dict(t=20, b=20, l=20, r=20),
        height=280,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_about() -> None:
    st.markdown('<p class="section-heading">About CardioSense AI</p>',
                unsafe_allow_html=True)
    st.markdown("""
    **CardioSense AI** is a final-year academic project demonstrating the application
    of interpretable machine learning to clinical cardiovascular risk stratification.

    #### Dataset
    Cleveland Heart Disease Dataset (UCI ML Repository) — 303 patients, 14 features.
    The model uses 11 clinical features as specified by the project mentor.

    #### Pipeline
    1. **Data Cleaning** — median/mode imputation for '?' values
    2. **SMOTE** — synthetic minority oversampling to address class imbalance
    3. **Scaling** — StandardScaler on numeric features (fit on train only)
    4. **Model Benchmarking** — 6 algorithms, 10-fold CV, ROC-AUC scoring
    5. **Hyperparameter Tuning** — GridSearchCV on the best algorithm
    6. **Calibration** — Platt scaling for reliable probabilities
    7. **Explainability** — SHAP waterfall plots per patient

    #### Tech Stack
    `Python` · `scikit-learn` · `XGBoost` · `SHAP` · `Streamlit` · `Plotly`

    #### Disclaimer
    This tool is intended **for educational and research purposes only**.
    It is **not a medical device** and should not be used for clinical decision-making
    without the supervision of a qualified healthcare professional.
    """)


if __name__ == "__main__":
    main()