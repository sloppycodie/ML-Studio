import itertools
from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder

from src.core.session_state import initialize_session_state
from src.models.regression import train_regression_model
from src.data.processor import process_dataset
from src.data.preview import get_head, get_tail, get_random_sample
from src.data.analyzer import get_column_summary
from src.data.exporter import export_analysis_report
from src.data.visualizer import (
    create_histogram,
    create_boxplot,
    create_correlation_heatmap,
    create_scatterplot,
)

from src.preprocessing.imputer import impute_missing_values
from src.preprocessing.encoder import one_hot_encode
from src.preprocessing.ordinal_encoder import ordinal_encode
from src.preprocessing.scaler import standard_scale, minmax_scale
from src.preprocessing.duplicates import remove_duplicates
from src.preprocessing.power_transformer import apply_power_transformer
from src.preprocessing.function_transformer import apply_function_transformer
from src.preprocessing.binning import apply_binning
from src.preprocessing.column_transformer import build_column_transformer
from src.preprocessing.pipeline_builder import build_pipeline
import csv
import io


def load_csv(file):
    """Read an uploaded CSV separated by ',' or ';'."""
    file.seek(0)
    content = file.read()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252")
    text = text.lstrip("\r\n")

    def column_count(sep):
        return len(next(csv.reader(io.StringIO(text), delimiter=sep), []))

    sep = max((",", ";"), key=column_count)
    return pd.read_csv(io.StringIO(text), sep=sep)

# ==================================================
# PAGE CONFIG + THEME (Graphite Flow)
# ==================================================

st.set_page_config(
    page_title="ML Studio", page_icon="🧠", layout="wide",
    initial_sidebar_state="collapsed",
)
initialize_session_state()

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@500&display=swap');
:root{--bg:#17181B;--s1:#202226;--s2:#2A2C31;--bar:#1B1C20;--line:#34373D;--tx:#F1F2F4;--mu:#A3A8B2;--ac:#FF7A59;}
.stApp{background:var(--bg);color:var(--tx);font-family:'DM Sans',sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer,section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"]{display:none!important;visibility:hidden;}
.block-container{padding-top:1.4rem;max-width:1280px;}
h1,h2,h3,h4{font-family:'DM Sans',sans-serif;letter-spacing:-.02em;color:var(--tx);}
.stApp p,.stApp li,.stApp label,[data-testid="stWidgetLabel"] p{color:var(--tx);}
[data-testid="stCaptionContainer"]{color:var(--mu);}

/* top bar */
.st-key-topbar{background:var(--bar);border:1px solid var(--line);border-radius:14px;padding:8px 18px 10px;margin-bottom:1.6rem;}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:1.15rem;white-space:nowrap;}
.brand i{width:12px;height:12px;border-radius:50%;background:var(--ac);display:inline-block;}
.st-key-topbar [role="radiogroup"]{gap:2px;flex-wrap:wrap;justify-content:center;}
.st-key-topbar [role="radiogroup"] label{padding:5px 11px;border-radius:99px;cursor:pointer;}
.st-key-topbar [role="radiogroup"] label:hover{background:var(--s2);}
.st-key-topbar [role="radiogroup"] label:has(input:checked){background:var(--s2);box-shadow:inset 0 -2px 0 var(--ac);}
.st-key-topbar [role="radiogroup"] label>div:first-child{display:none;}
.st-key-topbar [role="radiogroup"] label p{font-size:.84rem;color:var(--mu);white-space:nowrap;}
.st-key-topbar [role="radiogroup"] label:has(input:checked) p{color:var(--tx);}
.prog{height:3px;background:var(--line);border-radius:3px;margin-top:8px;overflow:hidden;}
.prog i{display:block;height:100%;background:var(--ac);border-radius:3px;}
.progt{font-family:'JetBrains Mono',monospace;font-size:.7rem;color:var(--mu);margin-top:4px;text-align:right;}

/* page header */
.ph{margin-bottom:1.2rem;}
.ph h1{font-size:2rem;font-weight:700;margin:0;padding:0;}
.ph p{color:var(--mu);margin:.3rem 0 0;}

/* cards + stepper */
.card{background:var(--s1);border:1px solid var(--line);border-radius:14px;padding:24px 28px;}
.card .k{font-family:'JetBrains Mono',monospace;font-size:.75rem;color:var(--ac);}
.card .h{font-size:1.25rem;font-weight:700;margin:.5rem 0;}
.card .d{color:var(--mu);font-size:.92rem;line-height:1.5;}
.empty{border:1px dashed var(--line);border-radius:14px;padding:40px 24px;text-align:center;color:var(--mu);}
.empty b{display:block;color:var(--tx);font-size:1.1rem;margin-bottom:.3rem;}
.flow{display:flex;align-items:flex-start;}
.fs{flex:1;display:flex;flex-direction:column;gap:10px;}
.fr{display:flex;align-items:center;}
.dot{width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;
font-weight:700;font-size:.85rem;border:2px solid var(--line);color:var(--mu);flex-shrink:0;}
.dot.done{background:var(--ac);border-color:var(--ac);color:#17181B;}
.dot.now{border-color:var(--ac);color:var(--ac);}
.ln{flex:1;height:2px;background:var(--line);}
.ln.done{background:var(--ac);}
.fs b{font-size:.95rem;}
.fs span{font-size:.8rem;color:var(--mu);padding-right:8px;}

/* widgets */
[data-testid="stMetric"]{background:var(--s1);border:1px solid var(--line);border-radius:12px;padding:14px 18px;}
[data-testid="stMetricLabel"]{color:var(--mu);}
[data-testid="stMetricValue"]{font-family:'JetBrains Mono',monospace;}
.stButton>button,.stDownloadButton>button,.stPopover>button{border-radius:8px;border:1px solid var(--line);
background:var(--s2);color:var(--tx);font-weight:500;}
.stButton>button:hover,.stDownloadButton>button:hover,.stPopover>button:hover{border-color:var(--ac);color:var(--ac);}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
background:var(--ac);color:#17181B;border:none;font-weight:700;}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:#FF9478;color:#17181B;}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{padding:8px 14px;color:var(--mu);}
.stTabs [aria-selected="true"]{color:var(--ac);}
.stTabs [data-baseweb="tab-highlight"]{background:var(--ac);}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px;overflow:hidden;}
[data-testid="stFileUploader"] section{background:var(--s2);border:1px dashed var(--line);border-radius:10px;}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,[data-baseweb="base-input"],
.stTextInput input,.stNumberInput input{background:var(--s2)!important;color:var(--tx)!important;border-color:var(--line)!important;}
[data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"]{background:var(--s2)!important;color:var(--tx)!important;}
[data-baseweb="tag"]{background:rgba(255,122,89,.18)!important;}
hr{border-color:var(--line);}
:focus-visible{outline:2px solid var(--ac);outline-offset:2px;}
@media(max-width:800px){.flow{flex-direction:column;gap:16px;}.ph h1{font-size:1.6rem;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

COLORS = ["#FF7A59", "#4FD1C5", "#F6C453", "#A78BFA", "#60A5FA", "#F472B6"]
PAGES = [
    "Dashboard", "Data Explorer", "EDA", "Preprocessing Lab",
    "Pipeline Builder", "Model Playground", "Model Evaluation", "Prediction Studio",
]
NEXT = {
    "Dashboard": "Data Explorer", "Data Explorer": "EDA", "EDA": "Preprocessing Lab",
    "Preprocessing Lab": "Pipeline Builder", "Pipeline Builder": "Model Playground",
    "Model Playground": "Model Evaluation",
}
STEPS = ["Upload", "Explore", "Clean", "Pipeline", "Train", "Evaluate"]
PLOT_IDS = itertools.count()

# Session defaults that every page relies on
for _k, _v in {
    "history": [], "visited": set(), "model_runs": [], "uploader_n": 0,
    "pipeline_result": None, "pipeline_config": None, "preprocessing_pipeline": None,
    "model_training_result": None, "model_data_stamp": None, "dataset_version": 0,
}.items():
    st.session_state.setdefault(_k, _v)
if not isinstance(st.session_state.get("workflow_status"), dict):
    st.session_state.workflow_status = {
        "dataset_loaded": False, "preprocessing_configured": False,
        "pipeline_created": False, "model_trained": False, "model_evaluated": False,
    }


# ==================================================
# HELPERS
# ==================================================

def html(s):
    st.markdown(s, unsafe_allow_html=True)


def header(title, subtitle):
    html(f'<div class="ph"><h1>{title}</h1><p>{subtitle}</p></div>')


def get_numerical_columns(df):
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical_columns(df):
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()


def show_df(df, **kwargs):
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, **kwargs)


def style(fig, h=320):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#C9CDD4"),
        margin=dict(l=10, r=10, t=48, b=10), height=h, colorway=COLORS,
        legend=dict(orientation="h", y=-0.12),
    )
    fig.update_xaxes(gridcolor="#2A2C31")
    fig.update_yaxes(gridcolor="#2A2C31")
    return fig


def plot(fig, note="Nothing to chart for this dataset.", h=320):
    if fig is None:
        st.info(note)
        return
    style(fig, h)
    key = f"plot_{next(PLOT_IDS)}"
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, key=key)


def donut(labels, values, center, title):
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.7, sort=False, textinfo="none",
        marker=dict(colors=COLORS, line=dict(color="#202226", width=2))))
    fig.update_layout(title=title, annotations=[dict(
        text=center, x=0.5, y=0.5, showarrow=False,
        font=dict(size=22, family="JetBrains Mono", color="#F1F2F4"))])
    return fig


def completeness_donut(df):
    total = max(df.shape[0] * df.shape[1], 1)
    miss = int(df.isnull().sum().sum())
    return donut(["Filled", "Missing"], [total - miss, miss],
                 f"{100 * (1 - miss / total):.1f}%", "Completeness")


def dtype_donut(df):
    n, c = len(get_numerical_columns(df)), len(get_categorical_columns(df))
    parts = {"Numerical": n, "Categorical": c, "Other": df.shape[1] - n - c}
    parts = {k: v for k, v in parts.items() if v}
    return donut(list(parts), list(parts.values()), str(df.shape[1]), "Column types")


def missing_bar(df, title="Missing values by column", top=10):
    m = df.isnull().mean() * 100
    m = m[m > 0].sort_values().tail(top)
    if m.empty:
        return None
    fig = go.Figure(go.Bar(
        x=m.values, y=m.index, orientation="h", marker_color=COLORS[0],
        text=[f"{v:.1f}%" for v in m.values], textposition="outside"))
    fig.update_layout(title=title, xaxis_title="% missing")
    return fig


def corr_pairs_bar(df, top=8):
    nums = get_numerical_columns(df)
    if len(nums) < 2:
        return None
    c = df[nums].corr()
    pairs = c.where(np.triu(np.ones(c.shape), 1).astype(bool)).stack()
    if pairs.empty:
        return None
    pairs = pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(top)[::-1]
    fig = go.Figure(go.Bar(
        x=pairs.values, y=[f"{a} × {b}" for a, b in pairs.index], orientation="h",
        marker_color=[COLORS[0] if v >= 0 else COLORS[1] for v in pairs.values]))
    fig.update_layout(title="Strongest correlations", xaxis=dict(range=[-1, 1]))
    return fig


def counts_bar(df, col, top=10):
    vc = df[col].value_counts().head(top)[::-1]
    if vc.empty:
        return None
    fig = go.Figure(go.Bar(x=vc.values, y=vc.index.astype(str), orientation="h", marker_color=COLORS[1]))
    fig.update_layout(title=f"Top values in {col}")
    return fig


def histogram_grid(df, cols):
    cols = cols[:6]
    if not cols:
        return None
    fig = make_subplots(rows=(len(cols) + 2) // 3, cols=min(3, len(cols)), subplot_titles=cols)
    for i, c in enumerate(cols):
        fig.add_trace(go.Histogram(x=df[c], marker_color=COLORS[i % 6], showlegend=False),
                      row=i // 3 + 1, col=i % 3 + 1)
    fig.update_layout(title="Distributions at a glance")
    return fig


def show_dataset_download(df, filename="processed_dataset.csv", label="Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), filename, "text/csv")


def show_dataset_metrics(df):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", f"{int(df.isnull().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")


def require_dataset(key="working_dataset"):
    df = st.session_state.get(key)
    if df is None:
        html('<div class="empty"><b>No dataset loaded</b>'
             "Open the Dataset menu at the top right and upload a CSV.</div>")
        st.stop()
    return df


def flash():
    msg = st.session_state.pop("flash", None)
    if msg:
        getattr(st, msg[0])(msg[1])


def go_to(p):
    st.session_state.nav = p


def next_step(page):
    nxt = NEXT.get(page)
    if nxt is None or st.session_state.get("working_dataset") is None:
        return
    if page == "Model Playground" and st.session_state.get("model_training_result") is None:
        return
    st.divider()
    st.button(f"Continue to {nxt}  →", key=f"next_{page}", on_click=go_to, args=(nxt,))


def reset_workspace():
    for k in ["original_dataset", "working_dataset", "dataset_report", "dataset_name",
              "loaded_file_signature", "pipeline_result", "pipeline_config",
              "preprocessing_pipeline", "model_training_result", "trained_model",
              "evaluation_results", "model_data_stamp"]:
        st.session_state[k] = None
    st.session_state.history = []
    st.session_state.visited = set()
    st.session_state.model_runs = []
    st.session_state.workflow_status = {k: False for k in st.session_state.workflow_status}
    st.session_state.uploader_n += 1  # a new key clears the uploader widget


def workflow():
    ss = st.session_state
    has = ss.get("original_dataset") is not None
    explored = bool({"EDA", "Data Explorer"} & ss.get("visited", set()))
    return [
        has, has and explored, bool(ss.get("history")),
        ss.get("pipeline_result") is not None,
        ss.get("model_training_result") is not None,
        bool(ss.workflow_status.get("model_evaluated")),
    ]


def nav_label(p):
    ss = st.session_state
    has = ss.get("original_dataset") is not None
    trained = ss.get("model_training_result") is not None
    n = len(ss.get("history", []))
    badge = {
        "Preprocessing Lab": f"  {n}" if n else "",
        "Pipeline Builder": "  ✓" if ss.get("pipeline_result") is not None else "",
        "Model Playground": "  ✓" if trained else "",
        "Model Evaluation": "  ✓" if ss.workflow_status.get("model_evaluated") else "",
        "Prediction Studio": "  soon",
    }.get(p, "")
    locked = (not has and p not in ("Dashboard", "Prediction Studio")) or \
             (has and p == "Model Evaluation" and not trained)
    return f"{p}{badge}" + ("  🔒" if locked else "")


def commit(result, label, summary=None):
    st.session_state.history.append((label, st.session_state.working_dataset.copy()))
    st.session_state.working_dataset = result
    st.session_state.workflow_status["preprocessing_configured"] = True
    text = f"{label} applied. Undo it any time from the left panel."
    if summary is not None:
        text += f"\n\n{summary}"
    st.session_state.flash = ("success", text)
    st.rerun()


def run(label, fn):
    try:
        out = fn()
    except Exception as e:
        st.error(f"{label} failed: {e}")
        return
    summary = None
    if isinstance(out, tuple):
        out, summary = out
    commit(out, label, summary)


def pick_columns(label, options, key):
    select_all = st.checkbox("Select all", key=f"all_{key}")
    return st.multiselect(label, options, default=options if select_all else [])


def make_pipeline_from_config(cfg, exclude=None):
    """Build a fresh pipeline from saved settings, leaving out the target column."""
    num = [c for c in cfg["numerical"] if c != exclude]
    cat = [c for c in cfg["categorical"] if c != exclude]
    transformers = []
    if num:
        scaler = StandardScaler() if cfg["scaling"] == "StandardScaler" else MinMaxScaler()
        transformers.append(("numerical_scaling", scaler, num))
    if cat:
        transformers.append(("categorical_encoding",
                             OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    if not transformers:
        raise ValueError("The saved pipeline has no columns left after removing the target.")
    pre = build_column_transformer(transformers=transformers, remainder=cfg["remainder"])
    return build_pipeline([("preprocessor", pre)])


# ==================================================
# TOP BAR: brand, dynamic navigation, dataset menu
# ==================================================

if st.session_state.get("nav") not in PAGES:
    st.session_state.nav = "Dashboard"

try:
    bar = st.container(key="topbar")
except TypeError:
    bar = st.container()

with bar:
    try:
        c_brand, c_nav, c_data = st.columns([1.1, 8, 1.5], vertical_alignment="center")
    except TypeError:
        c_brand, c_nav, c_data = st.columns([1.1, 8, 1.5])

    with c_brand:
        html('<div class="brand"><i></i>ML Studio</div>')

    with c_nav:
        page = st.radio("Navigation", PAGES, horizontal=True, key="nav",
                        format_func=nav_label, label_visibility="collapsed")

    with c_data:
        name = st.session_state.get("dataset_name")
        menu = st.popover if hasattr(st, "popover") else st.expander
        with menu(name if name else "Upload CSV"):
            uploaded_file = st.file_uploader(
                "Upload CSV dataset", type=["csv"],
                key=f"shared_dataset_uploader_{st.session_state.uploader_n}")
            if uploaded_file is not None:
                signature = (uploaded_file.name, uploaded_file.size)
                if st.session_state.get("loaded_file_signature") != signature:
                    try:
                        df_loaded = load_csv(uploaded_file)
                        clean_file = io.BytesIO(df_loaded.to_csv(index=False).encode("utf-8"))
                        clean_file.name = uploaded_file.name
                        report = process_dataset(clean_file)
                        ss = st.session_state
                        ss.original_dataset = df_loaded.copy()
                        ss.working_dataset = df_loaded.copy()
                        ss.dataset_report = report
                        ss.dataset_name = uploaded_file.name
                        ss.loaded_file_signature = signature
                        ss.dataset_version += 1
                        ss.pipeline_result = None
                        ss.pipeline_config = None
                        ss.preprocessing_pipeline = None
                        ss.model_training_result = None
                        ss.trained_model = None
                        ss.evaluation_results = None
                        ss.model_data_stamp = None
                        ss.model_runs = []
                        ss.history = []
                        ss.visited = set()
                        ss.workflow_status = {
                            "dataset_loaded": True, "preprocessing_configured": False,
                            "pipeline_created": False, "model_trained": False,
                            "model_evaluated": False,
                        }
                        st.rerun()
                    except Exception as e:
                        st.error(f"Could not read this file: {e}")

            cur = st.session_state.get("working_dataset")
            if cur is not None:
                st.caption(f"{st.session_state.dataset_name}: {cur.shape[0]:,} rows × {cur.shape[1]} cols")
                show_dataset_download(cur, "working_dataset.csv", "Download working data")
                st.button("Reset workspace", on_click=reset_workspace,
                          help="Remove the dataset and clear every result.")
            else:
                st.caption("No dataset loaded yet.")

    done_flags = workflow()
    pct = int(100 * sum(done_flags) / len(STEPS))
    html(f'<div class="prog"><i style="width:{pct}%"></i></div>'
         f'<div class="progt">{sum(done_flags)} of {len(STEPS)} steps complete</div>')


# ==================================================
# DASHBOARD
# ==================================================

def page_dashboard():
    header("From raw CSV to model-ready data", "Upload, clean, model and evaluate in one workspace.")

    ss = st.session_state
    has = ss.get("original_dataset") is not None
    df = ss.get("working_dataset")
    done = workflow()
    active = next((i for i, d in enumerate(done) if not d), len(STEPS))
    hist, pipe, runs = ss.history, ss.pipeline_result, ss.model_runs
    result = ss.get("model_training_result")

    subs = [
        f"{df.shape[0]:,} rows loaded" if has else "Waiting for a CSV",
        "Previewed and charted" if done[1] else "Stats and charts",
        f"{len(hist)} steps applied" if hist else "Impute, encode, scale",
        f"{pipe.shape[1]} features" if pipe is not None else "Reusable transformer",
        f"R² {result['metrics']['R2 Score']:.2f}" if result else "Regression models",
        "Reviewed" if done[5] else "Residuals and errors",
    ]
    steps = ""
    for i, t in enumerate(STEPS):
        cls = "done" if done[i] else ("now" if i == active else "")
        line = f'<div class="ln {"done" if done[i] else ""}"></div>' if i < len(STEPS) - 1 else ""
        steps += (f'<div class="fs"><div class="fr"><div class="dot {cls}">{i + 1}</div>{line}</div>'
                  f"<b>{t}</b><span>{subs[i]}</span></div>")
    html(f'<div class="card"><div class="flow">{steps}</div></div>')
    st.write("")

    if not has:
        html('<div class="empty"><b>No dataset loaded</b>Open the Dataset menu at the top right to upload a CSV.</div>')
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", f"{int(df.isnull().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    c5.metric("Models trained", len(runs))
    st.write("")

    miss = int(df.isnull().sum().sum())
    nxt = [
        ("Upload a CSV", "Use the Dataset menu at the top right.", None),
        ("Explore your data", "Check distributions, correlations and missing values.", "EDA"),
        ("Fill the missing values" if miss else "Prepare your features",
         "Impute gaps first, then encode and scale." if miss else "Encode categories and scale numbers.",
         "Preprocessing Lab"),
        ("Build your pipeline", "Combine your transformers into one reusable step.", "Pipeline Builder"),
        ("Train a model", "Pick a target column and a regression algorithm.", "Model Playground"),
        ("Evaluate the model", "Check residuals, errors and the fit.", "Model Evaluation"),
        ("Workspace complete", "Train another algorithm to compare the results.", "Model Playground"),
    ][active]

    a, b, c = st.columns([1, 1, 1.1], gap="medium")
    with a:
        plot(completeness_donut(df), h=280)
    with b:
        plot(dtype_donut(df), h=280)
    with c:
        html(f'<div class="card" style="min-height:240px"><div class="k">Suggested next step</div>'
             f'<div class="h">{nxt[0]}</div><div class="d">{nxt[1]}</div></div>')
        if nxt[2]:
            st.button(f"Open {nxt[2]}", type="primary", on_click=go_to, args=(nxt[2],))

    a, b = st.columns(2, gap="medium")
    with a:
        plot(missing_bar(df), "No missing values. Your data is complete.")
    with b:
        fig = corr_pairs_bar(df)
        if fig is None and get_categorical_columns(df):
            fig = counts_bar(df, get_categorical_columns(df)[0])
        plot(fig, "Add numerical columns to see correlations.")

    if runs:
        plot(runs_fig(runs, "R2 Score", "R² score by run"), h=300)


# ==================================================
# DATA EXPLORER
# ==================================================

def page_explorer():
    header("Data Explorer", "Inspect the dataset exactly as you uploaded it.")
    df = require_dataset("original_dataset")
    report = st.session_state.dataset_report

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{report['shape']['rows']:,}")
    c2.metric("Columns", report["shape"]["columns"])
    c3.metric("Duplicate rows", report["duplicate_rows"])
    st.write("")

    try:
        t_prev, t_cols, t_stats, t_insp, t_exp = st.tabs(
            ["Preview", "Columns", "Statistics", "Column inspector", "Export"])

        with t_prev:
            p1, p2 = st.columns([1, 2])
            kind = p1.selectbox("Show", ["First rows", "Last rows", "Random sample"])
            n = p2.slider("Number of rows", 1, max(1, len(df)), min(10, max(1, len(df))))
            fn = {"First rows": get_head, "Last rows": get_tail}.get(kind, get_random_sample)
            show_df(fn(df, n))

        with t_cols:
            a, b = st.columns(2)
            with a:
                plot(missing_bar(df), "No missing values in this dataset.")
            with b:
                plot(dtype_donut(df))
            st.markdown("#### Column information")
            show_df(report["column_info"])
            st.markdown("#### Missing values")
            show_df(report["missing_values"])
            st.caption(f"Memory usage: {report['memory_usage'] / 1024:.2f} KB")

        with t_stats:
            plot(histogram_grid(df, get_numerical_columns(df)), "No numerical columns to chart.", h=460)
            st.markdown("#### Numerical")
            show_df(report["numerical_stats"])
            st.markdown("#### Categorical")
            if report["categorical_stats"].empty:
                st.info("This dataset has no categorical columns.")
            else:
                show_df(report["categorical_stats"])

        with t_insp:
            column = st.selectbox("Choose a column", df.columns.tolist())
            s = get_column_summary(df, column)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Data type", s["data_type"])
            m2.metric("Missing", s["missing_values"])
            m3.metric("Unique", s["unique_values"])
            m4.metric("Total", s["total_values"])
            if column in get_numerical_columns(df):
                a, b = st.columns(2)
                with a:
                    plot(create_histogram(df, column))
                with b:
                    plot(create_boxplot(df, column))
            else:
                plot(counts_bar(df, column))

        with t_exp:
            st.write("Download the full analysis report as a CSV file.")
            st.download_button(
                "Download analysis report",
                export_analysis_report(report).to_csv().encode("utf-8"),
                "dataset_analysis_report.csv", "text/csv")
    except Exception as e:
        st.error(f"Could not process the dataset: {e}")


# ==================================================
# EDA
# ==================================================

def page_eda():
    header("Exploratory Data Analysis", "See distributions, categories and relationships in your working dataset.")
    df = require_dataset()
    nums, cats = get_numerical_columns(df), get_categorical_columns(df)

    try:
        t_over, t_dist, t_corr, t_rel, t_cat = st.tabs(
            ["Overview", "Distribution", "Correlation", "Relationships", "Categories"])

        with t_over:
            plot(histogram_grid(df, nums), "No numerical columns to chart.", h=460)
            a, b = st.columns(2)
            with a:
                plot(missing_bar(df), "No missing values.")
            with b:
                plot(dtype_donut(df))

        with t_dist:
            if not nums:
                st.info("This dataset has no numerical columns.")
            else:
                col = st.selectbox("Numerical column", nums)
                a, b = st.columns(2)
                with a:
                    plot(create_histogram(df, col))
                with b:
                    plot(create_boxplot(df, col))

        with t_corr:
            if len(nums) < 2:
                st.info("Correlation needs at least two numerical columns.")
            else:
                a, b = st.columns([1.4, 1])
                with a:
                    plot(create_correlation_heatmap(df), h=420)
                with b:
                    plot(corr_pairs_bar(df), h=420)

        with t_rel:
            if len(nums) < 2:
                st.info("Scatterplots need at least two numerical columns.")
            else:
                a, b = st.columns(2)
                x = a.selectbox("X axis", nums, key="eda_x")
                y = b.selectbox("Y axis", [c for c in nums if c != x], key="eda_y")
                plot(create_scatterplot(df, x, y), h=420)

        with t_cat:
            if not cats:
                st.info("This dataset has no categorical columns.")
            else:
                col = st.selectbox("Categorical column", cats)
                a, b = st.columns(2)
                with a:
                    plot(counts_bar(df, col))
                with b:
                    vc = df[col].value_counts().head(8)
                    plot(donut(vc.index.astype(str).tolist(), vc.values.tolist(),
                               str(df[col].nunique()), "Share of top values"))
    except Exception as e:
        st.error(f"EDA failed: {e}")


# ==================================================
# PREPROCESSING LAB
# ==================================================

HINTS = {
    "Missing value imputation": "Fill empty cells using a statistic or a constant.",
    "One-hot encoding": "Turn each category into its own 0/1 column.",
    "Ordinal encoding": "Map ordered categories (Low, Medium, High) to numbers.",
    "Standard scaling": "Rescale to mean 0 and standard deviation 1.",
    "Min-max scaling": "Rescale values into the 0 to 1 range.",
    "Remove duplicates": "Drop rows that appear more than once.",
    "Power transformation": "Make skewed data closer to a normal distribution.",
    "Function transformation": "Apply log, square root, square or reciprocal.",
    "Binning": "Group continuous values into discrete bins.",
}


def render_operation(op, df):
    num, cat = get_numerical_columns(df), get_categorical_columns(df)

    if op == "Missing value imputation":
        ns = st.selectbox("Numerical strategy", ["mean", "median", "most_frequent", "constant"])
        cs = st.selectbox("Categorical strategy", ["most_frequent", "constant"])
        nv = st.number_input("Numerical fill value", value=0.0) if ns == "constant" else 0
        cv = st.text_input("Categorical fill value", value="Unknown") if cs == "constant" else "Unknown"
        if st.button("Apply imputation", type="primary"):
            run(op, lambda: impute_missing_values(
                df, numerical_strategy=ns, categorical_strategy=cs,
                numerical_fill_value=nv, categorical_fill_value=cv))
        return

    if op == "Remove duplicates":
        keep = st.selectbox(
            "Which duplicate to keep", ["first", "last", False],
            format_func=lambda x: {"first": "Keep first", "last": "Keep last"}.get(x, "Remove all copies"))
        if st.button("Remove duplicate rows", type="primary"):
            run(op, lambda: remove_duplicates(df, keep=keep))
        return

    if op == "Ordinal encoding":
        if not cat:
            st.info("There are no categorical columns to encode.")
            return
        col = st.selectbox("Column", cat)
        order = st.text_input("Category order, lowest first", placeholder="Low, Medium, High")
        if st.button("Apply ordinal encoding", type="primary"):
            cats = [c.strip() for c in order.split(",") if c.strip()]
            if not cats:
                st.warning("Enter the category order, separated by commas.")
            else:
                run(op, lambda: ordinal_encode(df, [col], [cats]))
        return

    pool = cat if op == "One-hot encoding" else num
    if not pool:
        st.info("There are no suitable columns for this operation.")
        return
    cols = pick_columns("Columns", pool, op)

    p = {}
    if op == "Power transformation":
        p["method"] = st.selectbox("Method", ["yeo-johnson", "box-cox"])
        p["standardize"] = st.checkbox("Standardize output", value=True)
    elif op == "Function transformation":
        p["function"] = st.selectbox("Function", ["log1p", "sqrt", "square", "reciprocal"])
    elif op == "Binning":
        p["n_bins"] = int(st.number_input("Number of bins", min_value=2, max_value=20, value=5))
        p["strategy"] = st.selectbox("Strategy", ["uniform", "quantile"])

    actions = {
        "One-hot encoding": lambda: one_hot_encode(df, cols),
        "Standard scaling": lambda: standard_scale(df, cols),
        "Min-max scaling": lambda: minmax_scale(df, cols),
        "Power transformation": lambda: apply_power_transformer(df, cols, **p),
        "Function transformation": lambda: apply_function_transformer(df, cols, **p),
        "Binning": lambda: apply_binning(df, cols, **p),
    }
    if st.button(f"Apply {op.lower()}", type="primary"):
        if not cols:
            st.warning("Select at least one column.")
        else:
            run(op, actions[op])


def compare_charts(original, df):
    shared = [c for c in get_numerical_columns(df) if c in original.columns]
    a, b = st.columns(2)
    with a:
        if not shared:
            st.info("No original numerical columns remain to compare.")
        else:
            col = st.selectbox("Compare column", shared)
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=original[col], name="Original", marker_color=COLORS[4], opacity=0.6))
            fig.add_trace(go.Histogram(x=df[col], name="Working", marker_color=COLORS[0], opacity=0.6))
            fig.update_layout(barmode="overlay", title=f"{col}: before vs after")
            plot(fig)
    with b:
        keep = [c for c in original.columns if original[c].isnull().any()]
        if not keep:
            st.info("The original dataset had no missing values.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=keep, y=[original[c].isnull().sum() for c in keep],
                                 name="Original", marker_color=COLORS[4]))
            fig.add_trace(go.Bar(x=keep, y=[df[c].isnull().sum() if c in df else 0 for c in keep],
                                 name="Working", marker_color=COLORS[0]))
            fig.update_layout(barmode="group", title="Missing values: before vs after")
            plot(fig)


def page_preprocessing():
    header("Preprocessing Lab", "Clean and transform the working dataset. Every step can be undone.")
    df = require_dataset()
    history = st.session_state.history

    flash()
    show_dataset_metrics(df)
    st.write("")

    left, right = st.columns([1, 1.7], gap="large")

    with left:
        st.subheader("Operation")
        op = st.selectbox("Choose an operation", list(HINTS), label_visibility="collapsed")
        st.caption(HINTS[op])
        render_operation(op, df)

        st.divider()
        u, r = st.columns(2)
        if u.button("Undo last step", disabled=not history):
            _, previous = history.pop()
            st.session_state.working_dataset = previous
            st.rerun()
        if r.button("Reset all", disabled=not history):
            st.session_state.working_dataset = st.session_state.original_dataset.copy()
            st.session_state.history = []
            st.session_state.pipeline_result = None
            st.rerun()

    with right:
        t_data, t_cmp, t_hist, t_types = st.tabs(["Data", "Before vs after", "History", "Column types"])
        with t_data:
            show_df(df, height=420)
            show_dataset_download(df)
        with t_cmp:
            compare_charts(st.session_state.original_dataset, df)
        with t_hist:
            if not history:
                st.info("No changes yet. Pick an operation on the left and apply it.")
            else:
                st.markdown("\n".join(f"{i}. {n}" for i, (n, _) in enumerate(history, 1)))
        with t_types:
            show_df(pd.DataFrame({
                "type": df.dtypes.astype(str), "missing": df.isnull().sum(), "unique": df.nunique()}))


# ==================================================
# PIPELINE BUILDER
# ==================================================

def page_pipeline():
    header("Pipeline Builder", "Combine transformers into one reusable preprocessing pipeline.")
    df = require_dataset()
    nums, cats = get_numerical_columns(df), get_categorical_columns(df)

    flash()
    left, right = st.columns([1, 1.7], gap="large")

    with left:
        st.subheader("Configure")
        sel_num = st.multiselect("Numerical columns", nums)
        scaling = st.selectbox("Numerical scaling", ["StandardScaler", "MinMaxScaler"])
        sel_cat = st.multiselect("Categorical columns (one-hot encoded)", cats)
        remainder = st.selectbox(
            "Columns you did not select", ["drop", "passthrough"],
            format_func=lambda x: "Drop them" if x == "drop" else "Keep unchanged")

        if st.button("Build and run pipeline", type="primary"):
            if not sel_num and not sel_cat:
                st.warning("Select at least one column to transform.")
            else:
                try:
                    cfg = {"numerical": sel_num, "categorical": sel_cat,
                           "scaling": scaling, "remainder": remainder}
                    pipe = make_pipeline_from_config(cfg)
                    arr = pipe.fit_transform(df)
                    names = pipe.named_steps["preprocessor"].get_feature_names_out()
                    ss = st.session_state
                    ss.pipeline_result = pd.DataFrame(arr, columns=names, index=df.index)
                    ss.pipeline_config = cfg          # lets Model Playground rebuild it safely
                    ss.preprocessing_pipeline = pipe
                    ss.workflow_status["pipeline_created"] = True
                    ss.flash = ("success", "Pipeline built. It is now available in Model Playground.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Pipeline failed: {e}")

    with right:
        st.subheader("Output")
        result = st.session_state.pipeline_result
        if result is None:
            html('<div class="empty"><b>Nothing built yet</b>Configure the pipeline and press Build.</div>')
            return

        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{result.shape[0]:,}")
        c2.metric("Input columns", df.shape[1])
        c3.metric("Output features", result.shape[1])

        t_data, t_charts = st.tabs(["Transformed data", "Charts"])
        with t_data:
            show_df(result, height=360)
            show_dataset_download(result, "pipeline_transformed_dataset.csv")
        with t_charts:
            src = pd.Series([c.split("__")[0] for c in result.columns]).value_counts()
            a, b = st.columns(2)
            with a:
                fig = go.Figure(go.Bar(x=src.index, y=src.values, marker_color=COLORS[:len(src)]))
                fig.update_layout(title="Output features by step")
                plot(fig)
            with b:
                feat = st.selectbox("Inspect a feature", result.columns.tolist())
                fig = go.Figure(go.Histogram(x=result[feat], marker_color=COLORS[0]))
                fig.update_layout(title=feat)
                plot(fig)


# ==================================================
# MODEL PLAYGROUND
# ==================================================

def runs_fig(runs, metric, title):
    labels = [f"#{i} {r['model_type']}" for i, r in enumerate(runs, 1)]
    vals = [r["metrics"][metric] for r in runs]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=COLORS[:1] * len(vals),
                           text=[f"{v:.3f}" for v in vals], textposition="outside"))
    fig.update_layout(title=title)
    return fig


def stale_warning():
    ss = st.session_state
    stamp = ss.get("model_data_stamp")
    if stamp is not None and stamp != (len(ss.history), ss.dataset_version):
        st.warning("The data changed after this model was trained. Retrain to use your latest preprocessing.")


def train_model(df, target, model_type, test_size, rs, alpha, degree, use_pipeline):
    ss = st.session_state
    pipe = None
    if use_pipeline:
        cfg = ss.get("pipeline_config")
        if not cfg:
            raise ValueError("Build a preprocessing pipeline first, or choose automatic preprocessing.")
        missing = [c for c in cfg["numerical"] + cfg["categorical"] if c not in df.columns]
        if missing:
            raise ValueError(f"Pipeline columns no longer in the dataset: {missing}. Rebuild the pipeline.")
        pipe = make_pipeline_from_config(cfg, exclude=target)
    return train_regression_model(
        df=df, target_column=target, model_type=model_type, test_size=float(test_size),
        random_state=int(rs), alpha=float(alpha), degree=int(degree), preprocessing_pipeline=pipe)


def avp_fig(p):
    lo, hi = min(p["Actual"].min(), p["Predicted"].min()), max(p["Actual"].max(), p["Predicted"].max())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["Actual"], y=p["Predicted"], mode="markers", name="Predictions",
                             marker=dict(color=COLORS[0], opacity=0.7, size=7)))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                             line=dict(color=COLORS[1], dash="dash")))
    fig.update_layout(title="Actual vs predicted", xaxis_title="Actual", yaxis_title="Predicted")
    return fig


def page_playground():
    header("Model Playground", "Train and compare regression algorithms.")
    df = require_dataset()
    ss = st.session_state
    nums = get_numerical_columns(df)

    if len(df) < 5:
        st.warning("At least 5 rows are required to train a model.")
        return
    if not nums:
        st.warning("No numerical target column is available.")
        return

    flash()
    left, right = st.columns([1, 1.7], gap="large")

    with left:
        st.subheader("Setup")
        target = st.selectbox("Target column", nums)
        model_type = st.selectbox(
            "Regression algorithm",
            ["Linear Regression", "Polynomial Regression", "Ridge Regression", "Lasso Regression"])
        test_size = st.slider("Test size", 0.10, 0.40, 0.20, 0.05)
        rs = st.number_input("Random state", min_value=0, value=42, step=1)
        alpha, degree = 1.0, 2
        if model_type in ("Ridge Regression", "Lasso Regression"):
            alpha = st.number_input("Alpha (regularization strength)", min_value=0.0001,
                                    value=1.0, step=0.1, format="%.4f")
        if model_type == "Polynomial Regression":
            degree = st.slider("Polynomial degree", 2, 5, 2)
        choice = st.radio("Preprocessing", ["Automatic preprocessing", "Use Pipeline Builder pipeline"])

        if st.button("Train model", type="primary"):
            try:
                result = train_model(df, target, model_type, test_size, rs, alpha, degree,
                                     choice == "Use Pipeline Builder pipeline")
            except Exception as e:
                st.error(f"Model training failed: {e}")
            else:
                ss.model_training_result = result
                ss.selected_model = model_type
                ss.trained_model = result["model"]
                ss.evaluation_results = result["metrics"]
                ss.model_data_stamp = (len(ss.history), ss.dataset_version)
                ss.model_runs.append({"model_type": model_type, "target": target, "metrics": result["metrics"]})
                ss.workflow_status["model_trained"] = True
                ss.workflow_status["model_evaluated"] = False
                ss.flash = ("success", f"{model_type} trained successfully.")
                st.rerun()

        if ss.model_runs and st.button("Clear run history"):
            ss.model_runs = []
            st.rerun()

    with right:
        result = ss.get("model_training_result")
        if result is None:
            html('<div class="empty"><b>No model yet</b>Choose a target and algorithm, then press Train.</div>')
            return

        stale_warning()
        m = result["metrics"]
        st.caption(f"{result['model_type']} · target: {result['target_column']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{m['MAE']:.4f}")
        m2.metric("RMSE", f"{m['RMSE']:.4f}")
        m3.metric("R² score", f"{m['R2 Score']:.4f}")

        t_res, t_cmp, t_pred = st.tabs(["Results", "Compare runs", "Predictions"])
        with t_res:
            a, b = st.columns([1.6, 1])
            with a:
                plot(avp_fig(result["predictions"]), h=340)
            with b:
                tr, te = result["training_rows"], result["testing_rows"]
                plot(donut(["Training", "Testing"], [tr, te], f"{tr + te:,}", "Data split"), h=340)
            st.caption(f"Training rows: {result['training_rows']} · Testing rows: {result['testing_rows']} "
                       f"· Features: {result['feature_count']}")
        with t_cmp:
            runs = ss.model_runs
            if len(runs) < 2:
                st.info("Train at least two models to compare them here.")
            else:
                a, b = st.columns(2)
                with a:
                    plot(runs_fig(runs, "R2 Score", "R² score (higher is better)"))
                with b:
                    plot(runs_fig(runs, "RMSE", "RMSE (lower is better)"))
        with t_pred:
            show_df(result["predictions"], height=380)


# ==================================================
# MODEL EVALUATION
# ==================================================

def gauge_r2(r2):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=r2, number=dict(font=dict(family="JetBrains Mono", size=34)),
        gauge=dict(axis=dict(range=[min(0, r2), 1]), bar=dict(color=COLORS[0]),
                   bgcolor="#2A2C31", borderwidth=0,
                   steps=[dict(range=[min(0, r2), 0.4], color="#3A2F2C"),
                          dict(range=[0.4, 0.7], color="#3A3526"),
                          dict(range=[0.7, 1], color="#223A37")])))
    fig.update_layout(title="R² score")
    return fig


def resid_scatter(p):
    fig = go.Figure(go.Scatter(x=p["Predicted"], y=p["Residual"], mode="markers",
                               marker=dict(color=COLORS[0], opacity=0.7, size=7)))
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS[2])
    fig.update_layout(title="Residuals vs predicted", xaxis_title="Predicted", yaxis_title="Residual")
    return fig


def resid_hist(p):
    fig = go.Figure(go.Histogram(x=p["Residual"], nbinsx=25, marker_color=COLORS[1]))
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS[2])
    fig.update_layout(title="Residual distribution", xaxis_title="Residual", yaxis_title="Count")
    return fig


def qq_fig(p):
    r = np.sort(p["Residual"].to_numpy(dtype=float))
    n = len(r)
    if n < 3:
        return None
    q = np.array([NormalDist().inv_cdf((i - 0.5) / n) for i in range(1, n + 1)])
    mu, sd = r.mean(), r.std() or 1.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=q, y=r, mode="markers", name="Residuals",
                             marker=dict(color=COLORS[3], size=6, opacity=0.8)))
    fig.add_trace(go.Scatter(x=[q[0], q[-1]], y=[mu + sd * q[0], mu + sd * q[-1]], mode="lines",
                             name="Normal reference", line=dict(color=COLORS[2], dash="dash")))
    fig.update_layout(title="Normal Q-Q plot of residuals",
                      xaxis_title="Theoretical quantiles", yaxis_title="Residual")
    return fig


def cum_error_fig(p):
    e = np.sort(p["Absolute Error"].to_numpy(dtype=float))
    fig = go.Figure(go.Scatter(x=e, y=np.arange(1, len(e) + 1) / len(e) * 100, mode="lines",
                               line=dict(color=COLORS[4], width=3)))
    fig.update_layout(title="Share of predictions within an error", xaxis_title="Absolute error",
                      yaxis_title="% of predictions")
    return fig


def error_by_bin_fig(p):
    try:
        bins = pd.qcut(p["Actual"], 5, duplicates="drop")
    except ValueError:
        return None
    g = p.groupby(bins, observed=True)["Absolute Error"].mean()
    fig = go.Figure(go.Bar(x=[str(i) for i in g.index], y=g.values, marker_color=COLORS[5]))
    fig.update_layout(title="Mean absolute error by actual-value range", yaxis_title="Mean absolute error")
    return fig


def page_evaluation():
    header("Model Evaluation", "Check how well the latest model fits and where it goes wrong.")
    ss = st.session_state
    result = ss.get("model_training_result")

    if result is None:
        html('<div class="empty"><b>No trained model found</b>Train a model in Model Playground first.</div>')
        st.button("Go to Model Playground", type="primary", on_click=go_to, args=("Model Playground",))
        return

    ss.workflow_status["model_evaluated"] = True
    stale_warning()
    metrics = result["metrics"]
    p = result["predictions"].copy()
    p["Absolute Error"] = p["Residual"].abs()
    p["Squared Error"] = p["Residual"] ** 2

    st.caption(f"{result['model_type']} · target: {result['target_column']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{metrics['MAE']:.4f}")
    c2.metric("MSE", f"{metrics['RMSE'] ** 2:.4f}")
    c3.metric("RMSE", f"{metrics['RMSE']:.4f}")
    c4.metric("R² score", f"{metrics['R2 Score']:.4f}")
    st.caption("Lower MAE, MSE and RMSE mean smaller errors. R² is the share of target variation the model explains.")

    t_fit, t_res, t_err, t_sum = st.tabs(["Fit", "Residuals", "Errors", "Summary"])

    with t_fit:
        a, b = st.columns([1.6, 1])
        with a:
            plot(avp_fig(p), h=380)
        with b:
            plot(gauge_r2(metrics["R2 Score"]), h=380)
        st.caption("Points close to the dashed diagonal are accurate predictions.")

    with t_res:
        a, b = st.columns(2)
        with a:
            plot(resid_scatter(p))
        with b:
            plot(resid_hist(p))
        plot(qq_fig(p), "Not enough test rows for a Q-Q plot.")
        st.caption("Residuals should scatter randomly around zero with no pattern.")

    with t_err:
        e1, e2, e3 = st.columns(3)
        e1.metric("Mean absolute error", f"{p['Absolute Error'].mean():.4f}")
        e2.metric("Median absolute error", f"{p['Absolute Error'].median():.4f}")
        e3.metric("Maximum absolute error", f"{p['Absolute Error'].max():.4f}")
        a, b = st.columns(2)
        with a:
            plot(cum_error_fig(p))
        with b:
            plot(error_by_bin_fig(p), "Not enough variation in actual values to group.")
        st.markdown("#### Largest prediction errors")
        show_df(p.nlargest(10, "Absolute Error"))

    with t_sum:
        r2 = metrics["R2 Score"]
        if r2 >= 0.9:
            st.success("The model explains a very high proportion of target variation.")
        elif r2 >= 0.7:
            st.info("The model shows a reasonably strong fit, but may be improved.")
        elif r2 >= 0.4:
            st.warning("The model has moderate explanatory power. Investigate features and assumptions.")
        else:
            st.warning("The model has weak explanatory power. Review the data, features and model choice.")
        st.markdown(
            f"- Training rows: {result['training_rows']}\n"
            f"- Testing rows: {result['testing_rows']}\n"
            f"- Features used: {result['feature_count']}\n"
            f"- Model: {result['model_type']}")


# ==================================================
# PREDICTION STUDIO (ON HOLD)
# ==================================================

def page_prediction():
    header("Prediction Studio", "Predict on new data with your trained model.")
    html('<div class="empty"><b>On hold</b>Prediction Studio is intentionally paused and will be built later.</div>')


# ==================================================
# ROUTER
# ==================================================

st.session_state.visited.add(page)

ROUTES = {
    "Dashboard": page_dashboard,
    "Data Explorer": page_explorer,
    "EDA": page_eda,
    "Preprocessing Lab": page_preprocessing,
    "Pipeline Builder": page_pipeline,
    "Model Playground": page_playground,
    "Model Evaluation": page_evaluation,
    "Prediction Studio": page_prediction,
}
ROUTES[page]()
next_step(page)
