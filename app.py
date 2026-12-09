from pathlib import Path
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.data_loader import load_sample_data, validate_dataset, prepare_dataset, quality_report
from ts_pages.about import render as render_about
from ts_pages.model_lab import render as render_model_lab
from ts_pages.insights import render as render_insights
from ts_pages.quality import render as render_quality
from ts_pages.preprocessing import render as render_preprocessing
from ts_pages.model_insights import render as render_model_insights
from ts_pages.report_centre import render as render_report_centre
from ts_pages.prediction_lab import render as render_prediction_lab
from utils.history_store import save_prediction, load_history, clear_history, build_pdf
from utils.i18n import t

st.set_page_config(page_title="TerraSpectra | Crop Intelligence", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --forest:#173d2e; --green:#26734d; --mint:#eaf4ec; --muted:#718078; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#f4f7f4; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#102b22,#183f30); }
[data-testid="stSidebar"] * { color:#eff8f0; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 10px; border-radius:9px; }
/* Make the sidebar language selector readable on the dark green sidebar. */
[data-testid="stSidebar"] [data-testid="stSelectbox"] label {
  color: #eff8f0 !important;
  font-weight: 600;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  background-color: #f7fbf7 !important;
  border: 1px solid #b9d6c0 !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] span {
  color: #173d2e !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {
  fill: #173d2e !important;
  color: #173d2e !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input {
  color: #173d2e !important;
}

.hero { background:linear-gradient(115deg,#123629 0%,#1d5a40 62%,#4b8b61 100%); padding:30px 34px; border-radius:20px; color:white; margin:4px 0 22px; box-shadow:0 10px 28px rgba(20,65,43,.12); }
.hero h1 { font-family:Manrope,sans-serif; font-size:2.25rem; font-weight:800; margin:0 0 8px; color:white; letter-spacing:-.04em; }
.hero p { color:#dcece0; margin:0; font-size:1rem; }
.eyebrow { text-transform:uppercase; letter-spacing:.15em; font-size:.7rem; font-weight:700; color:#b9ddc2; margin-bottom:10px; }
.metric-card { background:#fff; border:1px solid #e3ebe4; padding:17px 18px; border-radius:15px; min-height:112px; box-shadow:0 3px 12px rgba(23,61,46,.035); }
.metric-label { color:#64756a; font-size:.82rem; font-weight:600; }
.metric-value { color:#173d2d; font-family:Manrope,sans-serif; font-size:1.8rem; font-weight:800; margin-top:7px; }
.metric-note { color:#87938b; font-size:.75rem; margin-top:2px; }
.section-title { color:#183d2d; font-family:Manrope,sans-serif; font-weight:800; font-size:1.12rem; margin:14px 0 9px; }
.helper { color:#718078; font-size:.84rem; }
div[data-testid="stMetric"] { background:white; border:1px solid #e3ebe4; padding:14px 16px; border-radius:14px; }
.stButton>button, .stDownloadButton>button { border-radius:10px; font-weight:600; }
[data-testid="stDataFrame"] { border:1px solid #e3ebe4; border-radius:12px; overflow:hidden; }
hr { border-color:#e2eae3; }
.block-container { max-width: 1440px; padding-top: 1.6rem; padding-bottom: 2.8rem; }
[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,.08); }
[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 5px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.045);
  transition: all .18s ease; padding: 9px 11px; margin: 1px 0;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background: rgba(255,255,255,.11); border-color: rgba(255,255,255,.15);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background: rgba(175,224,186,.17); border-color: rgba(190,231,198,.30);
}
.sidebar-brand { display:flex; align-items:center; gap:10px; margin:5px 0 3px; }
.brand-mark { width:40px;height:40px;border-radius:13px;background:linear-gradient(145deg,#bde4c3,#5d9b70);
 display:flex;align-items:center;justify-content:center;font-size:22px;box-shadow:0 5px 16px rgba(0,0,0,.15); }
.brand-name {font-family:Manrope,sans-serif;font-size:1.35rem;font-weight:800;line-height:1.1;color:#fff;}
.brand-sub {font-size:.62rem;letter-spacing:.14em;color:#bdd6c5;margin-top:4px;}
.nav-label {font-size:.66rem;font-weight:800;letter-spacing:.16em;color:#a9cbb3;padding:15px 0 5px;}
.topbar {display:flex;justify-content:space-between;align-items:center;padding:2px 0 14px;margin-bottom:8px;border-bottom:1px solid #e3ebe4;}
.topbar-kicker {font-size:.72rem;letter-spacing:.13em;text-transform:uppercase;color:#75877b;font-weight:700;}
.topbar-status {display:inline-flex;align-items:center;gap:7px;border:1px solid #d8e8da;background:#eef7ef;color:#28613e;border-radius:99px;padding:6px 11px;font-size:.72rem;font-weight:700;}
.status-dot {width:7px;height:7px;border-radius:50%;background:#3b9a5b;display:inline-block;}
.hero { position:relative; overflow:hidden; }
.hero:after {content:"";position:absolute;width:230px;height:230px;border:1px solid rgba(255,255,255,.12);border-radius:50%;right:-55px;top:-110px;box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025);}
div[data-testid="stTabs"] button {font-weight:650;}
.stButton>button[kind="primary"] {background:linear-gradient(110deg,#1b6542,#328257);border:0;}
.stButton>button[kind="primary"]:hover {background:linear-gradient(110deg,#155537,#276d48);}
@media (max-width: 760px) {
 .block-container {padding-left:1rem;padding-right:1rem;}
 .hero {padding:23px 22px;border-radius:16px;}
 .hero h1 {font-size:1.75rem;}
 .metric-value {font-size:1.5rem;}
}
</style>
""", unsafe_allow_html=True)

if "uploaded_df" not in st.session_state: st.session_state.uploaded_df = None
if "prediction_history" not in st.session_state: st.session_state.prediction_history = []

# Use the user's supplied complete dataset as the default project dataset.
project_data_path = ROOT / "data" / "terraspectra_filtered_data.csv"
try:
    if project_data_path.exists():
        project_df = prepare_dataset(pd.read_csv(project_data_path))
    else:
        project_df = prepare_dataset(load_sample_data())
except Exception as exc:
    st.error("TerraSpectra could not load its bundled dataset. Check that the CSV in the data folder is present and readable.")
    with st.expander("Technical details"):
        st.code(str(exc))
    st.stop()

df = st.session_state.uploaded_df if st.session_state.uploaded_df is not None else project_df

PAGES = {
    "Start Here": ("✦", "A simple guide to using TerraSpectra"),
    "Overview": ("⌂", "Your crop intelligence summary"),
    "Crop Health Insights": ("▥", "Crop-wise, label-wise and region-wise patterns"),
    "Dataset Quality & Validation": ("✓", "Check missing data, measurements and NDVI consistency"),
    "Data Cleaning & Preprocessing": ("⚒", "Clean, transform and export a working copy"),
    "Data Analysis Lab": ("◫", "Explore measurements and data quality"),
    "Model Training & Evaluation": ("⚙", "Compare baseline ML classifiers"),
    "Automated Model Insights": ("◎", "Understand feature importance and prediction sensitivity"),
    "Smart Crop Health Report": ("▧", "Generate a combined PDF and metrics summary"),
    "Crop Health Prediction": ("✳", "Run an interactive model demonstration"),
    "Data Workspace": ("▤", "Upload, filter and validate datasets"),
    "Spectral Lab": ("〰", "Inspect available spectral measurements"),
    "Disease Demo": ("◇", "Explore the illustrative NDVI rule"),
    "Prediction History": ("◷", "Review saved analyses and reports"),
    "About Project": ("ⓘ", "Project scope and methodology"),
}

with st.sidebar:
    st.markdown(
        "<div class='sidebar-brand'><div class='brand-mark'>🌿</div>"
        "<div><div class='brand-name'>TerraSpectra</div>"
        "<div class='brand-sub'>CROP INTELLIGENCE</div></div></div>",
        unsafe_allow_html=True,
    )
    language = st.selectbox("Language / భాష", ["English", "తెలుగు"],
                            index=0 if st.session_state.get("ui_language", "English") == "English" else 1,
                            key="ui_language")
    st.markdown("<div class='nav-label'>WORKSPACE / పని ప్రదేశం</div>", unsafe_allow_html=True)
    page = st.radio(t("Navigate", language), list(PAGES.keys()), index=0,
                    format_func=lambda name: f"{PAGES[name][0]}   {t(name, language)}",
                    label_visibility="collapsed", key="main_navigation")
    st.divider()
    st.markdown("<div class='nav-label'>CURRENT DATA</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-size:.86rem;font-weight:700;color:#f1f8f2'>{len(df):,} records loaded</div>"
        "<div style='font-size:.7rem;color:#b9d4c0;margin-top:3px'>Active workspace dataset</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='nav-label'>PROJECT STATUS</div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:.76rem;line-height:1.8;color:#d7e8db'>"
        "● Guided user workflow<br>● Exploratory ML tools<br>● Downloadable reports</div>"
        "<div style='font-size:.65rem;color:#a9c5b0;margin-top:14px;line-height:1.6'>TERRASPECTRA · v1.8<br>ACADEMIC RESEARCH PROTOTYPE</div>",
        unsafe_allow_html=True,
    )

page_icon, page_hint = PAGES[page]
st.markdown(
    f"<div class='topbar'><div><div class='topbar-kicker'>TerraSpectra / {t(page, language)}</div>"
    f"<div style='font-size:.82rem;color:#64756a;margin-top:3px'>{page_hint}</div></div>"
    "<div class='topbar-status'><span class='status-dot'></span> Workspace active</div></div>",
    unsafe_allow_html=True,
)


def hero(title, subtitle):
    st.markdown(f"<div class='hero'><div class='eyebrow'>HYPERSPECTRAL AGRICULTURE · PROTOTYPE</div><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)


def metric_card(label, value, note):
    st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>", unsafe_allow_html=True)


def plot_layout(fig, height=330):
    fig.update_layout(height=height, margin=dict(t=20,b=15,l=10,r=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#405247")
    return fig


def _set_navigation(target):
    """Set navigation before the radio widget is created on the next run."""
    st.session_state["main_navigation"] = target

if page == "Start Here":
    hero(t("welcome", language), t("sub", language))
    st.markdown(f"<div style='background:#fff;border:1px solid #e3ebe4;border-radius:16px;padding:18px 20px;margin-bottom:14px'><div style='font-size:1.05rem;font-weight:800;color:#173d2e'>{t('what', language)}</div><p style='color:#607268;margin:7px 0 0'>{t('desc', language)}</p></div>", unsafe_allow_html=True)
    st.subheader(t("guide", language))
    steps = [(1,"s1","s1d"),(2,"s2","s2d"),(3,"s3","s3d"),(4,"s4","s4d")]
    cols = st.columns(2)
    for i, (num, title_key, desc_key) in enumerate(steps):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"<div style='font-size:.72rem;color:#328257;font-weight:800'>STEP {num}</div><div style='font-size:1.02rem;font-weight:800;color:#173d2e;margin:4px 0'>{t(title_key, language)}</div><div style='font-size:.88rem;color:#64756a'>{t(desc_key, language)}</div>", unsafe_allow_html=True)
    st.subheader(t("begin", language))
    c1, c2, c3 = st.columns(3)
    with c1:
        st.button(t("dash", language), width="stretch", type="primary", on_click=_set_navigation, args=("Overview",))
    with c2:
        st.button(t("upload", language), width="stretch", on_click=_set_navigation, args=("Data Workspace",))
    with c3:
        st.button(t("try", language), width="stretch", on_click=_set_navigation, args=("Crop Health Prediction",))
    st.info(t("tip", language))
    with st.expander(t("important", language)):
        if language == "తెలుగు":
            st.markdown("- **ఇది చేయగలదు:** అందించిన పంట ఆరోగ్య లేబుళ్లను చూపడం, కొలతలను సారాంశం చేయడం, గ్రాఫ్‌లు చూపడం మరియు ప్రాథమిక ML మోడళ్లను డెమోగా చూపడం.\n- **ప్రస్తుతం చేయలేనివి:** నిర్దిష్ట వ్యాధిని గుర్తించడం, నిర్ధారణ చేయడం, వ్యాధి వ్యాప్తిని అంచనా వేయడం లేదా చికిత్స సూచించడం.\n- **కారణం:** ప్రస్తుత డేటాసెట్‌లో 18 రికార్డులు మాత్రమే ఉన్నాయి; వ్యాధి-ప్రత్యేక లేబుళ్లు మరియు స్వతంత్ర క్షేత్ర ధృవీకరణ లేవు.")
        else:
            st.markdown("- **It can:** display supplied crop-health labels, summarize measurements, visualize patterns and demonstrate baseline ML models.\n- **It cannot currently:** identify a specific crop disease, confirm a diagnosis, forecast an outbreak or recommend treatment.\n- **Why this matters:** the supplied dataset contains only 18 labelled records and does not include disease-specific labels or independent field validation.")


elif page == "Overview":
    hero("See beyond the visible.", "A clearer view of crop-health labels, vegetation measurements and sample patterns.")

    # Dashboard filters apply only to this overview; the underlying dataset remains unchanged.
    st.markdown("<div class='section-title'>Dashboard filters</div>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1, 1, 1.25])
    view = df.copy()
    if "crop" in view.columns:
        crop_options = sorted(view["crop"].dropna().astype(str).unique().tolist())
        chosen_crops = f1.multiselect("Crop varieties", crop_options, default=crop_options, key="overview_crops")
        view = view[view["crop"].astype(str).isin(chosen_crops)]
    if "health_status" in view.columns:
        status_options = sorted(view["health_status"].dropna().astype(str).unique().tolist())
        chosen_status = f2.multiselect("Health categories", status_options, default=status_options, key="overview_status")
        view = view[view["health_status"].astype(str).isin(chosen_status)]
    if "ndvi" in view.columns:
        ndvi_values = pd.to_numeric(view["ndvi"], errors="coerce").dropna()
        if not ndvi_values.empty:
            lo, hi = float(ndvi_values.min()), float(ndvi_values.max())
            if lo < hi:
                selected_range = f3.slider(
                    "NDVI range", min_value=lo, max_value=hi, value=(lo, hi),
                    key="overview_ndvi_range", help="Filters the dashboard to the selected observed NDVI range."
                )
                view = view[pd.to_numeric(view["ndvi"], errors="coerce").between(*selected_range)]
            else:
                f3.caption(f"All visible NDVI values: {lo:.3f}")
        else:
            f3.caption("No numeric NDVI values available.")
    if view.empty:
        st.warning("No records match these filters. Broaden the selections to see dashboard insights.")
    else:
        total = len(view)
        status_clean = view["health_status"].astype(str).str.strip().str.lower() if "health_status" in view else pd.Series([], dtype=str)
        healthy = int((status_clean == "healthy").sum())
        risk = int(status_clean.isin(["at risk", "at_risk", "risk"]).sum())
        affected = int(status_clean.isin(["affected", "diseased", "unhealthy"]).sum())
        mean_ndvi = pd.to_numeric(view["ndvi"], errors="coerce").mean() if "ndvi" in view else np.nan
        crop_count = view["crop"].nunique() if "crop" in view else 0

        st.markdown("<div class='section-title'>Workspace snapshot</div>", unsafe_allow_html=True)
        cols = st.columns(5)
        cards = [
            ("Visible samples", f"{total:,}", "After dashboard filters"),
            ("Crop varieties", f"{crop_count:,}", "Distinct crop labels"),
            ("Healthy-labelled", f"{healthy:,}", "Supplied health labels"),
            ("At-risk-labelled", f"{risk:,}", "Supplied health labels"),
            ("Mean NDVI", f"{mean_ndvi:.3f}" if pd.notna(mean_ndvi) else "—", "Descriptive average"),
        ]
        for col, (label, value, note) in zip(cols, cards):
            with col:
                metric_card(label, value, note)

        st.markdown("<div class='section-title'>Crop health insights</div>", unsafe_allow_html=True)
        left, right = st.columns([0.9, 1.25])
        with left:
            if len(status_clean):
                counts = status_clean.str.title().value_counts().rename_axis("Status").reset_index(name="Samples")
                fig = px.pie(
                    counts, names="Status", values="Samples", hole=.66,
                    color="Status",
                    color_discrete_map={"Healthy": "#39865b", "At Risk": "#e5ad4b", "Affected": "#c96b59"},
                )
                fig.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(plot_layout(fig, 330), width="stretch")
            else:
                st.info("Add a health_status column to view label distribution.")
        with right:
            if {"crop", "health_status"}.issubset(view.columns):
                counts = view.groupby(["crop", "health_status"], dropna=False).size().reset_index(name="Samples")
                fig = px.bar(
                    counts, x="crop", y="Samples", color="health_status", barmode="stack",
                    color_discrete_map={"Healthy": "#39865b", "At Risk": "#e5ad4b", "Affected": "#c96b59"},
                    labels={"crop": "Crop", "health_status": "Health label", "Samples": "Samples"},
                )
                fig.update_layout(legend_title_text="Health label", xaxis_title="", yaxis_title="Samples")
                st.plotly_chart(plot_layout(fig, 330), width="stretch")
            elif {"crop", "ndvi"}.issubset(view.columns):
                agg = view.groupby("crop", as_index=False)["ndvi"].mean().sort_values("ndvi", ascending=False)
                fig = px.bar(agg, x="crop", y="ndvi", color="ndvi", range_y=[0, 1], color_continuous_scale=["#dcebdd", "#246342"])
                fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="Mean NDVI")
                st.plotly_chart(plot_layout(fig, 330), width="stretch")
            else:
                st.info("Crop and health labels are required for the crop comparison.")

        st.markdown("<div class='section-title'>Measurement relationships</div>", unsafe_allow_html=True)
        if {"ndvi", "nir"}.issubset(view.columns):
            scatter_args = {"color": "health_status"} if "health_status" in view.columns else {}
            if "crop" in view.columns:
                scatter_args["symbol"] = "crop"
            fig = px.scatter(
                view, x="ndvi", y="nir", hover_name="sample_id" if "sample_id" in view.columns else None,
                **scatter_args, labels={"ndvi": "NDVI", "nir": "Near-infrared (NIR)", "health_status": "Health label"},
                color_discrete_map={"Healthy": "#39865b", "At Risk": "#e5ad4b", "Affected": "#c96b59"},
            )
            fig.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))
            st.plotly_chart(plot_layout(fig, 350), width="stretch")
            st.caption("This scatter plot shows association in the selected records; it does not establish causation or validate a disease detector.")
        elif {"crop", "ndvi"}.issubset(view.columns):
            agg = view.groupby("crop", as_index=False)["ndvi"].mean()
            fig = px.bar(agg, x="crop", y="ndvi", color="crop")
            st.plotly_chart(plot_layout(fig, 320), width="stretch")

        st.markdown("<div class='section-title'>Filtered sample records</div>", unsafe_allow_html=True)
        st.dataframe(view.head(12), width="stretch", hide_index=True)
        st.download_button(
            "Download filtered dashboard data",
            view.to_csv(index=False).encode("utf-8"),
            file_name="terraspectra_dashboard_filtered.csv",
            mime="text/csv",
        )
    st.caption("Dashboard filters affect only this page. All statistics describe the selected records; the complete dataset contains only 18 labelled samples, so findings are exploratory.")

elif page == "Data Analysis Lab":
    hero("Data analysis lab", "Explore the supplied crop-health dataset, spectral measurements and data-quality limitations.")
    st.info("This analysis uses your complete supplied CSV (18 rows). It is descriptive analysis, not a validated disease diagnosis or model evaluation.")
    numeric = df.select_dtypes(include="number").columns.tolist()
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Samples", f"{len(df):,}")
    with c2: st.metric("Crop types", int(df["crop"].nunique()) if "crop" in df else "—")
    with c3: st.metric("Health labels", int(df["health_status"].nunique()) if "health_status" in df else "—")
    with c4: st.metric("Missing cells", int(df.isna().sum().sum()))

    left, right = st.columns(2)
    with left:
        st.markdown("<div class='section-title'>Health labels by crop</div>", unsafe_allow_html=True)
        if {"crop", "health_status"}.issubset(df.columns):
            counts = df.groupby(["crop", "health_status"], dropna=False).size().reset_index(name="Samples")
            fig = px.bar(counts, x="crop", y="Samples", color="health_status", barmode="stack", title="Sample counts")
            st.plotly_chart(plot_layout(fig, 340), width="stretch")
    with right:
        st.markdown("<div class='section-title'>Numeric feature distributions</div>", unsafe_allow_html=True)
        feature_options = [c for c in numeric if c.lower() not in {"sample_id"}]
        if feature_options:
            feature = st.selectbox("Choose a measurement", feature_options, index=feature_options.index("ndvi") if "ndvi" in feature_options else 0)
            fig = px.histogram(df, x=feature, color="health_status" if "health_status" in df else None, nbins=10, marginal="box", title=f"Distribution of {feature}")
            st.plotly_chart(plot_layout(fig, 340), width="stretch")

    st.markdown("<div class='section-title'>Feature summary</div>", unsafe_allow_html=True)
    if numeric:
        st.dataframe(df[numeric].describe().T.rename_axis("Feature").reset_index(), width="stretch", hide_index=True)

    if len(numeric) >= 2:
        st.markdown("<div class='section-title'>Correlation between numeric features</div>", unsafe_allow_html=True)
        corr = df[numeric].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(plot_layout(fig, 390), width="stretch")
        st.caption("Correlations in this very small dataset are exploratory and should not be interpreted as causal relationships.")

    if {"crop", "ndvi"}.issubset(df.columns):
        st.markdown("<div class='section-title'>NDVI by crop and health label</div>", unsafe_allow_html=True)
        fig = px.box(df, x="crop", y="ndvi", color="health_status" if "health_status" in df else None, points="all", title="Observed NDVI values")
        st.plotly_chart(plot_layout(fig, 350), width="stretch")

    st.markdown("<div class='section-title'>NDVI consistency check</div>", unsafe_allow_html=True)
    if {"red", "nir", "ndvi"}.issubset(df.columns):
        red = pd.to_numeric(df["red"], errors="coerce")
        nir = pd.to_numeric(df["nir"], errors="coerce")
        denominator = nir + red
        calculated = (nir - red) / denominator.where(denominator != 0)
        check = df[[c for c in ["sample_id", "crop", "ndvi", "red", "nir"] if c in df]].copy()
        check["ndvi_from_red_nir"] = calculated
        check["absolute_difference"] = (pd.to_numeric(df["ndvi"], errors="coerce") - calculated).abs()
        st.dataframe(check, width="stretch", hide_index=True)
        st.warning("The supplied NDVI values do not appear to match the standard (NIR − Red) / (NIR + Red) calculation for these red/NIR columns. Confirm whether the columns are reflectance values, scaled values, or measurements from different processing steps before using NDVI as a model feature.")
        st.caption(f"Mean absolute difference: {check['absolute_difference'].mean():.3f}. This check assumes red and NIR are comparable reflectance measurements.")
    else:
        st.caption("Cannot recompute NDVI: red, nir and ndvi columns are required.")

    st.markdown("<div class='section-title'>Dataset limitations to address</div>", unsafe_allow_html=True)
    st.warning("Only 18 labelled records are available (9 Healthy, 5 At Risk, 4 Affected). This is too small for a dependable train/test split, robust cross-validation or claims of real-world predictive accuracy.")
    st.markdown("""- The file contains four broad measurement columns (NDVI, red, green, NIR), not a documented hyperspectral cube or a dense wavelength-resolved spectrum.
- There are no specific disease names, pathogen labels, collection dates, growth stages, sensor details or ground-truth protocol in this CSV.
- Samples from the same field/region may be related; random splitting could cause data leakage.
- Class imbalance and very small class counts make performance metrics unstable.""")
    st.download_button("Download current dataset", df.to_csv(index=False).encode("utf-8"), "terraspectra_analysis_dataset.csv", "text/csv")

elif page == "Crop Health Insights":
    render_insights(df, language=language)

elif page == "Dataset Quality & Validation":
    render_quality(df, language=language)

elif page == "Data Cleaning & Preprocessing":
    render_preprocessing(df, language=language)

elif page == "Model Training & Evaluation":
    render_model_lab(df)

elif page == "Automated Model Insights":
    render_model_insights(df, language=language)

elif page == "Smart Crop Health Report":
    render_report_centre(df, language=language)

elif page == "Crop Health Prediction":
    render_prediction_lab(df, language=language)

elif page == "Data Workspace":
    hero("Your data workspace", "Add a crop-measurement file or explore the dataset already included with TerraSpectra.")
    st.info("New to CSV files? You can start with the bundled dataset. Upload your own file only if it follows the column format shown below.")
    with st.expander("What should my CSV file contain?"):
        st.markdown(
            "**Required columns:** `sample_id`, `crop`, `health_status`, `ndvi`, `red`, `green`, `nir`.\n\n"
            "Each row should represent one crop sample. Measurement columns should contain numbers. "
            "Optional columns such as `region` or numeric `band_###` columns may also be included."
        )
        st.download_button(
            "Download example CSV",
            data=(ROOT / "data" / "sample_data.csv").read_bytes(),
            file_name="terraspectra_example.csv",
            mime="text/csv",
            width="stretch",
        )
    st.markdown("<div class='section-title'>1 · Upload your CSV file</div>",unsafe_allow_html=True)
    uploaded=st.file_uploader("Choose a CSV file",type=["csv"],help="One row per sample. Required columns: sample_id, crop, health_status, ndvi, red, green and nir.")
    if uploaded is not None:
        try:
            candidate=prepare_dataset(pd.read_csv(uploaded))
            ok,msg=validate_dataset(candidate)
            if ok:
                st.session_state.uploaded_df=candidate; df=candidate
                st.success(f"{msg} Loaded {len(candidate):,} rows and {len(candidate.columns)} columns.")
            else:
                st.error(msg)
        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV is empty. Please choose a CSV containing a header row and sample records.")
        except UnicodeDecodeError:
            st.error("The file encoding could not be read. Please save the file as UTF-8 CSV and upload it again.")
        except Exception as exc:
            st.error("Unable to read this CSV. Check that it is a valid, comma-separated CSV file.")
            with st.expander("Technical details"):
                st.code(str(exc))
    if st.session_state.uploaded_df is not None:
        if st.button("Restore bundled demonstration data"):
            st.session_state.uploaded_df=None; st.rerun()
    report=quality_report(df)
    st.markdown("<div class='section-title'>2 · Data quality snapshot</div>",unsafe_allow_html=True)
    q1,q2,q3,q4=st.columns(4)
    for col,label,value in zip([q1,q2,q3,q4],["Rows","Columns","Missing cells","Duplicate rows"],[report["rows"],report["columns"],report["missing_cells"],report["duplicate_rows"]]):
        with col: st.metric(label,f"{value:,}")
    if report["missing_cells"]: st.warning("Missing values detected. Review the column summary before model training.")
    else: st.success("No missing cells detected in the current dataset.")
    if report["duplicate_rows"]: st.warning(f"{report['duplicate_rows']} duplicate rows detected.")
    st.markdown("<div class='section-title'>3 · Filter and inspect records</div>",unsafe_allow_html=True)
    filtered=df.copy()
    f1,f2=st.columns(2)
    if "crop" in filtered:
        crops=sorted(filtered["crop"].dropna().astype(str).unique().tolist())
        selected=f1.multiselect("Filter by crop",crops,default=crops)
        filtered=filtered[filtered["crop"].astype(str).isin(selected)]
    if "health_status" in filtered:
        statuses=sorted(filtered["health_status"].dropna().astype(str).unique().tolist())
        selected_status=f2.multiselect("Filter by health label",statuses,default=statuses)
        filtered=filtered[filtered["health_status"].astype(str).isin(selected_status)]
    st.dataframe(filtered,width="stretch",hide_index=True)
    st.download_button("Download current filtered data",data=filtered.to_csv(index=False).encode("utf-8"),file_name="terraspectra_filtered_data.csv",mime="text/csv")
    st.markdown("<div class='section-title'>4 · Column profile</div>",unsafe_allow_html=True)
    summary=pd.DataFrame({"Column":df.columns,"Data type":[str(t) for t in df.dtypes],"Missing values":df.isna().sum().values,"Unique values":[df[c].nunique(dropna=True) for c in df.columns]})
    st.dataframe(summary,width="stretch",hide_index=True)
    st.caption("The current CSV uploader is for the tabular prototype schema. Full hyperspectral image cubes may require formats such as ENVI, TIFF or NumPy arrays and a separate ingestion pipeline.")

elif page == "Spectral Lab":
    hero("Spectral lab", "Explore reflectance measurements and compare crop samples across available bands.")
    band_cols=[c for c in df.columns if c.lower().startswith(("band_","band "))]
    base_bands=[c for c in ["blue","green","red","nir"] if c in df.columns]
    spectral_cols=band_cols if band_cols else base_bands
    if not spectral_cols:
        st.warning("No spectral band columns were found. Add numeric columns such as band_450, band_550, band_670, band_800 to your CSV.")
    else:
        st.caption(f"Visualizing {len(spectral_cols)} available measurement columns. These are reflectance-like values from the selected dataset; wavelength meaning depends on your data documentation.")
        sample_options=df["sample_id"].astype(str).tolist() if "sample_id" in df else [str(i) for i in df.index]
        chosen=st.selectbox("Select a sample",sample_options)
        idx=sample_options.index(chosen)
        row=df.iloc[idx]
        values=pd.to_numeric(row[spectral_cols],errors="coerce")
        chart_df=pd.DataFrame({"Band / measurement":spectral_cols,"Value":values.values}).dropna()
        fig=px.line(chart_df,x="Band / measurement",y="Value",markers=True,title=f"Measurement profile · {chosen}")
        fig.update_traces(line_color="#26734d",marker_size=8)
        st.plotly_chart(plot_layout(fig,390),width="stretch")
        st.markdown("<div class='section-title'>Selected sample details</div>",unsafe_allow_html=True)
        st.dataframe(row.to_frame("Value").astype("string"), width="stretch")
    if {"red","nir"}.issubset(df.columns):
        st.markdown("<div class='section-title'>NDVI distribution</div>",unsafe_allow_html=True)
        fig=px.histogram(df,x="ndvi",color="crop" if "crop" in df else None,nbins=15,barmode="overlay",opacity=.8)
        st.plotly_chart(plot_layout(fig,300),width="stretch")
        st.caption("NDVI is a vegetation index, not a disease diagnosis. Interpret it alongside crop type, growth stage, acquisition conditions and validated labels.")

elif page == "Disease Demo":
    hero("Disease analysis demo", "Explore how a future model interface could accept crop measurements and return an analysis.")
    st.warning("Illustrative demo only. The output below is generated by a simple NDVI threshold rule, not a trained disease model. It cannot identify a specific disease or guide treatment.")
    a,b=st.columns(2)
    with a:
        crop=st.selectbox("Crop type",["Maize","Rice","Wheat","Cotton"])
        ndvi=st.slider("NDVI value",0.0,1.0,0.72,0.01)
    with b:
        red=st.slider("Red reflectance",0.0,1.0,0.16,0.01)
        nir=st.slider("Near-infrared reflectance",0.0,1.0,0.74,0.01)
    if st.button("Run illustrative analysis",type="primary",width="stretch"):
        if ndvi>=0.65: result,explanation="Higher vegetation-index range","This value falls in the higher NDVI band used by the demo rule."
        elif ndvi>=0.45: result,explanation="Intermediate vegetation-index range","This value falls in the middle NDVI band used by the demo rule."
        else: result,explanation="Lower vegetation-index range","This value falls in the lower NDVI band used by the demo rule."
        demo_record={"time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"crop":crop,"ndvi":ndvi,"red":red,"nir":nir,"result":result}
        st.session_state.prediction_history.insert(0,demo_record)
        save_prediction(demo_record, source="Illustrative NDVI Demo")
        st.subheader("Demo output"); st.success(result); st.write(explanation)
        st.caption(f"Crop: {crop} · NDVI: {ndvi:.2f} · Red: {red:.2f} · NIR: {nir:.2f}")
        st.info("A genuine disease forecasting model requires labelled hyperspectral observations, suitable preprocessing, train/test separation, validation and independent evaluation. NDVI alone is insufficient to diagnose a disease.")

elif page == "Prediction History":
    hero("Prediction history", "Review saved ML predictions and illustrative demo analyses across app sessions.")
    hist_df=load_history()
    if not hist_df.empty:
        st.metric("Saved analysis records",len(hist_df))
        st.dataframe(hist_df,width="stretch",hide_index=True)
        c1,c2=st.columns(2)
        with c1:
            st.download_button("Download history as CSV",hist_df.to_csv(index=False).encode("utf-8"),"terraspectra_prediction_history.csv","text/csv",width="stretch")
        with c2:
            st.download_button("Download PDF report",build_pdf(hist_df),"terraspectra_prediction_report.pdf","application/pdf",width="stretch")
        if st.button("Clear all saved history",type="secondary"):
            clear_history(); st.session_state.prediction_history=[]; st.rerun()
    else:
        st.info("No saved analyses yet. Run a prediction or an illustrative demo to populate this page.")
    st.caption("History is stored locally in a SQLite database inside the project data folder. Deleting the project folder also deletes this local history unless you back up the database.")
    st.warning("Research prototype only: saved outputs are not validated diagnoses or treatment recommendations.")

else:
    render_about(language=language)

st.markdown("<hr><div style='text-align:center;color:#87938b;font-size:.76rem;padding:8px'>TerraSpectra · Crop Measurement Explorer · Academic prototype v1.7</div>",unsafe_allow_html=True)
