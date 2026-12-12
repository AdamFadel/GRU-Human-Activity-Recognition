from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DATA_DIR = ROOT / "dataset" / "processed_gru"
RAW_SENSOR_DIR = ROOT / "dataset" / "raw" / "MotionSense" / "A_DeviceMotion_data"
FEATURES = ["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]
FEATURE_ALIASES = {
    "useracceleration.x": "userAcceleration.x", "acceleration.x": "userAcceleration.x", "x": "userAcceleration.x",
    "useracceleration.y": "userAcceleration.y", "acceleration.y": "userAcceleration.y", "y": "userAcceleration.y",
    "useracceleration.z": "userAcceleration.z", "acceleration.z": "userAcceleration.z", "z": "userAcceleration.z",
}
CLASS_NAMES = ["Downstairs", "Jogging", "Sitting", "Standing", "Upstairs", "Walking"]
ACTIVITY_CODE_NAMES = {"dws": "Downstairs", "jog": "Jogging", "sit": "Sitting", "std": "Standing", "ups": "Upstairs", "wlk": "Walking"}
CLASS_COLORS = {
    "Downstairs": "#f59e0b", "Jogging": "#f97316", "Sitting": "#38bdf8",
    "Standing": "#a78bfa", "Upstairs": "#22c55e", "Walking": "#14b8a6",
}
MODELS = ["MLP baseline", "Original GRU", "Improved GRU"]

st.set_page_config(
    page_title="MotionSense | Human Activity Intelligence",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Data helpers
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_comparison() -> pd.DataFrame:
    path = FIGURES / "comparison_table.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df


@st.cache_data(show_spinner=False)
def load_per_seed() -> pd.DataFrame:
    frames = []
    for model_dir in ["baseline", "original_gru", "improved_gru"]:
        path = RESULTS / model_dir / "three_seed_test_results.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_per_class() -> pd.DataFrame:
    path = FIGURES / "per_class_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_top_confusions() -> pd.DataFrame:
    path = FIGURES / "top_confusions.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_participants() -> pd.DataFrame:
    path = FIGURES / "per_participant_accuracy.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def fmt_pct(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def model_row(df: pd.DataFrame, model: str) -> pd.Series | None:
    if df.empty or "Model" not in df.columns:
        return None
    matches = df[df["Model"].astype(str).str.casefold() == model.casefold()]
    return matches.iloc[0] if not matches.empty else None


def local_artifact_status() -> dict[str, bool]:
    confusion_matrices = []
    model_dirs = RESULTS.iterdir() if RESULTS.exists() else ()
    for model_dir in model_dirs:
        if not model_dir.is_dir():
            continue
        confusion_matrices.extend(model_dir.glob("confusion_matrix_all_seeds.png"))
        confusion_matrices.extend(model_dir.glob("seed_*/confusion_matrix.png"))
    confusion_csvs = []
    model_dirs = RESULTS.iterdir() if RESULTS.exists() else ()
    for model_dir in model_dirs:
        if not model_dir.is_dir():
            continue
        confusion_csvs.extend(model_dir.glob("confusion_matrix_all_seeds.csv"))
        confusion_csvs.extend(model_dir.glob("seed_*/confusion_matrix.csv"))
    return {
        "Raw MotionSense recordings": any((ROOT / "dataset" / "raw" / "MotionSense" / "A_DeviceMotion_data").glob("*/sub_*.csv")),
        "Processed data": all((DATA_DIR / name).exists() for name in ("X_train.npy", "X_val.npy", "X_test.npy", "y_train.npy", "y_val.npy", "y_test.npy")),
        "Improved GRU checkpoints (3 seeds)": len(list((RESULTS / "improved_gru").glob("seed_*/best_model.keras"))) == 3,
        "Original GRU checkpoints (3 seeds)": len(list((RESULTS / "original_gru").glob("seed_*/best_model.keras"))) == 3,
        "MLP checkpoints (3 seeds)": len(list((RESULTS / "baseline").glob("seed_*/best_model.keras"))) == 3,
        "Training scaler": (DATA_DIR / "scaler.joblib").exists(),
        "Label encoder": (DATA_DIR / "label_encoder.joblib").exists(),
        "Confusion matrices": len(confusion_matrices) == 12 and len(confusion_csvs) == 12,
    }


# -----------------------------------------------------------------------------
# Visual system
# -----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#e8f0fb; --muted:#91a4bd; --panel:#101d30; --panel2:#14243a; --line:rgba(148,163,184,.15); --cyan:#38d6d0; --blue:#609cff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 75% -10%, rgba(28,95,135,.22), transparent 35%), linear-gradient(140deg,#07111f 0%,#0a1627 48%,#091522 100%); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(7,17,31,.72); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0c192a 0%,#0a1422 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { color:#dce8f7; }
.block-container { padding-top:1.65rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; color:#f1f6ff; }
p, li, label, .stMarkdown { color:#c3d1e2; }
.small-muted { color:#91a4bd; font-size:.86rem; }
.eyebrow { color:#4de0d2; letter-spacing:.16em; text-transform:uppercase; font-weight:800; font-size:.70rem; }
.hero { padding:1.8rem 2rem; border:1px solid rgba(92,167,210,.23); border-radius:24px; background:linear-gradient(115deg,rgba(20,44,68,.96),rgba(12,31,49,.86) 58%,rgba(9,53,62,.55)); box-shadow:0 22px 60px rgba(0,0,0,.18); position:relative; overflow:hidden; }
.hero:after { content:''; position:absolute; width:280px; height:280px; right:-60px; top:-135px; border:1px solid rgba(56,214,208,.18); border-radius:50%; box-shadow:0 0 0 32px rgba(56,214,208,.035),0 0 0 65px rgba(56,214,208,.025); }
.hero h1 { font-size:2.45rem; line-height:1.08; margin:.5rem 0 .55rem 0; }
.hero p { max-width:780px; color:#aec1d5; font-size:1.02rem; margin-bottom:.2rem; }
.hero-tag { display:inline-block; border:1px solid rgba(56,214,208,.3); color:#6ce6db; border-radius:99px; padding:.28rem .65rem; font-size:.72rem; font-weight:700; margin-right:.35rem; }
.section-head { margin:1.55rem 0 .65rem 0; }
.metric-card { background:linear-gradient(145deg,rgba(20,36,57,.98),rgba(14,28,45,.95)); border:1px solid var(--line); border-radius:17px; padding:1rem 1.1rem; min-height:122px; box-shadow:0 10px 30px rgba(0,0,0,.10); }
.metric-label { color:#91a8c1; font-size:.78rem; font-weight:700; letter-spacing:.04em; text-transform:uppercase; }
.metric-value { font-family:'Space Grotesk'; color:#f3f8ff; font-size:1.85rem; font-weight:700; margin:.25rem 0 .08rem 0; }
.metric-note { color:#7dded4; font-size:.78rem; }
.panel { background:rgba(16,29,48,.88); border:1px solid var(--line); border-radius:18px; padding:1.1rem 1.2rem; }
.status-pill { border-radius:30px; display:inline-block; padding:.2rem .62rem; font-size:.72rem; font-weight:800; }
.ok { background:rgba(34,197,94,.13); color:#76e2a0; border:1px solid rgba(34,197,94,.25); }
.missing { background:rgba(245,158,11,.12); color:#f6c76b; border:1px solid rgba(245,158,11,.25); }
.info-pill { background:rgba(56,189,248,.12); color:#7dd3fc; border:1px solid rgba(56,189,248,.22); }
div[data-testid="stMetric"] { background:rgba(19,35,55,.88); border:1px solid var(--line); padding:14px 16px; border-radius:15px; }
div[data-testid="stMetricLabel"] p { color:#9eb2c9 !important; }
div[data-testid="stMetricValue"] { color:#f3f8ff !important; }
.stButton > button { border-radius:11px; border:1px solid rgba(56,214,208,.30); background:linear-gradient(110deg,#0b6470,#176a83); color:white; font-weight:700; min-height:2.55rem; }
.stButton > button:hover { border-color:#6ce6db; color:white; background:linear-gradient(110deg,#0e7781,#1c7795); }
.stDownloadButton > button { border-radius:10px; }
.stTextInput input,.stTextArea textarea,.stSelectbox div[data-baseweb="select"],.stNumberInput input { background:#102138 !important; color:#e9f2fc !important; border-color:rgba(148,163,184,.22) !important; }
[data-testid="stFileUploader"] { background:rgba(16,32,51,.65); border:1px dashed rgba(85,175,194,.35); border-radius:15px; padding:.5rem; }
[data-testid="stTabs"] button { color:#a9bdd2; }
hr { border-color:rgba(148,163,184,.14); }
[data-testid="stExpander"] { background:rgba(16,29,48,.75); border:1px solid var(--line); border-radius:12px; }
[data-testid="stChatMessage"] { background:rgba(16,29,48,.76); border:1px solid var(--line); border-radius:14px; }
footer { visibility:hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def section_title(title: str, subtitle: str | None = None):
    st.markdown(f"<div class='section-head'><h2 style='margin-bottom:.1rem'>{title}</h2>{f'<div class=small-muted>{subtitle}</div>' if subtitle else ''}</div>", unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str):
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>",
        unsafe_allow_html=True,
    )


def render_svg(path: Path, caption: str = ""):
    import base64
    if not path.exists():
        st.info(f"{path.name} is not available.")
        return
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    st.markdown(
        f"<div style='background:#f7fafc;border-radius:14px;padding:1rem;text-align:center'>"
        f"<img src='data:image/svg+xml;base64,{encoded}' style='max-width:100%;max-height:340px'/>"
        f"</div><div class='small-muted' style='text-align:center;margin-top:.3rem'>{caption}</div>",
        unsafe_allow_html=True,
    )


def plotly_dark(fig, height: int = 360):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,20,34,.15)",
        font=dict(family="DM Sans", color="#c5d5e7"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12, x=0),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.10)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.10)")
    return fig


# -----------------------------------------------------------------------------
# AI copilot: repo-grounded retrieval + optional local Ollama generation
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def knowledge_chunks() -> list[dict[str, str]]:
    sources = [
        ROOT / "README.md", ROOT / "dataset" / "README.md", ROOT / "config.py",
        ROOT / "src" / "preprocessing.py", ROOT / "src" / "model.py",
        ROOT / "src" / "improved_model.py", ROOT / "src" / "train.py",
        ROOT / "src" / "baseline.py", ROOT / "src" / "evaluation.py",
    ]
    docs: list[dict[str, str]] = []
    for path in sources:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        chunk, start = [], 1
        for i, line in enumerate(lines, 1):
            chunk.append(line)
            if len(chunk) >= 18 or i == len(lines):
                body = "\n".join(chunk).strip()
                if body:
                    docs.append({"source": str(path.relative_to(ROOT)), "line": str(start), "text": body})
                chunk, start = [], i + 1
    comparison = load_comparison()
    if not comparison.empty:
        docs.append({"source": "results/figures/comparison_table.csv", "line": "1", "text": comparison.to_string(index=False)})
    seed_results = load_per_seed()
    if not seed_results.empty:
        docs.append({"source": "results/*/three_seed_test_results.csv", "line": "1", "text": seed_results.to_string(index=False)})
    return docs


def retrieve_context(question: str, top_k: int = 5) -> list[dict[str, str]]:
    tokens = set(re.findall(r"[a-zA-Z0-9_\.]+|[\u0600-\u06ff]+", question.lower()))
    stop = {"what", "which", "when", "where", "who", "how", "why", "the", "and", "for", "with", "from", "this", "that", "are", "is", "can", "does", "يعني", "ايه", "ازاي", "ازاى", "هو", "هي", "في", "من", "على", "عن", "ده", "دي"}
    tokens -= stop
    scored = []
    for doc in knowledge_chunks():
        body = doc["text"].lower()
        words = set(re.findall(r"[a-zA-Z0-9_\.]+|[\u0600-\u06ff]+", body))
        overlap = len(tokens & words)
        phrase_bonus = 2 if question.lower() in body else 0
        score = overlap + phrase_bonus
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def local_answer(question: str, docs: list[dict[str, str]]) -> str:
    if not docs:
        return (
            "I could not find a strong match in the project files. Try asking about the dataset, "
            "preprocessing, GRU architecture, training settings, evaluation metrics, or saved results."
        )
    snippets = []
    for doc in docs[:4]:
        excerpt = doc["text"].strip()
        if len(excerpt) > 950:
            excerpt = excerpt[:950] + " …"
        snippets.append(f"**{doc['source']}** (starting near line {doc['line']})\n\n{excerpt}")
    return (
        "I am in **repository-grounded mode** (retrieval, not a generative model). These are the "
        "most relevant passages I found.\n\n" + "\n\n---\n\n".join(snippets)
    )


def ask_ollama(question: str, docs: list[dict[str, str]], host: str, model: str, history: list[dict[str, str]]) -> str:
    context = "\n\n".join(
        f"SOURCE: {d['source']} (line {d['line']})\n{d['text'][:1800]}" for d in docs[:5]
    )
    system = (
        "You are MotionSense Copilot for a university Human Activity Recognition project. "
        "Answer using only the supplied repository context. Do not invent files, model weights, "
        "dataset availability, or experimental claims. Distinguish paper results on WISDM from "
        "project results on MotionSense. If the context does not contain an answer, say so. "
        "Use clear, supportive explanations and explain technical terms when useful.\n\n"
        f"REPOSITORY CONTEXT:\n{context}"
    )
    messages = [{"role": "system", "content": system}]
    for item in history[-8:]:
        if item.get("role") in {"user", "assistant"}:
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": question})
    response = requests.post(
        host.rstrip("/") + "/api/chat",
        json={"model": model, "messages": messages, "stream": False}, timeout=90,
    )
    response.raise_for_status()
    return response.json().get("message", {}).get("content", "The local model returned an empty response.")


# -----------------------------------------------------------------------------
# Prediction utilities
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the uploaded neural network…")
def load_keras_model(model_bytes: bytes, suffix: str = ".keras"):
    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError("TensorFlow is not installed. Install it using requirements-ml.txt, then restart Streamlit.") from exc
    digest = hashlib.sha256(model_bytes).hexdigest()[:12]
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(model_bytes)
            temp_path = handle.name
        Dense = tf.keras.layers.Dense
        original_from_config = Dense.from_config
        original_from_config_descriptor = Dense.__dict__.get("from_config")
        try:
            Dense.from_config = classmethod(
                lambda cls, config: original_from_config.__func__(
                    cls,
                    {k: v for k, v in config.items()
                     if k != "quantization_config"}
                )
            )
            model = tf.keras.models.load_model(temp_path, compile=False)
        finally:
            if original_from_config_descriptor is None:
                del Dense.from_config
            else:
                Dense.from_config = original_from_config_descriptor
        return model, digest
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def parse_sensor_csv(uploaded) -> pd.DataFrame:
    frame = pd.read_csv(uploaded)
    renamed = {}
    for col in frame.columns:
        key = str(col).strip().lower().replace(" ", "")
        if key in FEATURE_ALIASES:
            renamed[col] = FEATURE_ALIASES[key]
    frame = frame.rename(columns=renamed)
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(
            "CSV must contain the 3 sensor columns: " + ", ".join(FEATURES) +
            ". Short aliases x, y, z are also accepted."
        )
    data = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    if data.isna().any().any() or not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("The selected sensor columns contain missing, infinite, or non-numeric values. Clean the CSV and retry.")
    if len(data) < 225:
        raise ValueError(f"The CSV has {len(data)} rows; at least 225 consecutive samples are required.")
    return data.tail(225).reset_index(drop=True)


def build_input_window(file_bytes: bytes, input_kind: str, local_scaler_path: Path) -> np.ndarray:
    if input_kind == "Pre-normalized .npy window":
        arr = np.load(io.BytesIO(file_bytes), allow_pickle=False)
        if arr.shape != (225, 3):
            raise ValueError(f"Expected a pre-normalized NumPy window with shape (225, 3); received {arr.shape}.")
        window = arr.astype(np.float32)
    else:
        data = parse_sensor_csv(io.BytesIO(file_bytes))
        if not local_scaler_path.exists():
            raise ValueError("Raw CSV prediction needs the project training scaler at dataset/processed_gru/scaler.joblib.")
        import joblib
        scaler = joblib.load(local_scaler_path)
        window = scaler.transform(data.to_numpy(dtype=np.float32)).astype(np.float32)
    if not np.isfinite(window).all():
        raise ValueError("The final model input contains NaN or infinite values.")
    return window


@st.cache_data(show_spinner=False)
def available_demo_recordings() -> dict[str, tuple[bytes, int, int, int, int]]:
    metadata_path = DATA_DIR / "test_window_metadata.csv"
    if not metadata_path.exists():
        return {}
    metadata = pd.read_csv(metadata_path)
    recordings = {}
    for code, activity in ACTIVITY_CODE_NAMES.items():
        candidates = metadata.loc[metadata["activity"] == code]
        for row in candidates.itertuples(index=False):
            start_sample = int(row.start_sample)
            end_sample = int(row.end_sample)
            if end_sample - start_sample + 1 != 225:
                continue
            raw_path = RAW_SENSOR_DIR / f"{code}_{int(row.trialID)}" / f"sub_{int(row.participantID)}.csv"
            if not raw_path.exists():
                continue
            raw = pd.read_csv(raw_path, usecols=FEATURES)
            window = raw.iloc[start_sample:end_sample + 1]
            values = window.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            if len(window) != 225 or not np.isfinite(values).all():
                continue
            recordings[activity] = (
                window.to_csv(index=False).encode("utf-8"),
                int(row.participantID),
                int(row.trialID),
                start_sample,
                end_sample,
            )
            break
    return recordings


def run_prediction(model_bytes: bytes, window: np.ndarray, suffix: str):
    model, digest = load_keras_model(model_bytes, suffix)
    shape = tuple(model.input_shape[1:])
    if shape != (225, 3):
        raise ValueError(f"Uploaded model expects input {shape}, but this project uses (225, 3).")
    pred = np.asarray(model.predict(window[None, ...], verbose=0))
    if pred.ndim != 2 or pred.shape[0] != 1 or pred.shape[1] != 6:
        raise ValueError(f"Model output must have shape (1, 6); received {pred.shape}.")
    probs = pred[0].astype(float)
    # Softmax model outputs are expected; normalise for robust display if needed.
    total = float(probs.sum())
    if total <= 0 or not np.isfinite(total):
        raise ValueError("The model returned invalid class scores.")
    probs = probs / total
    return probs, digest


# -----------------------------------------------------------------------------
# Pages
# -----------------------------------------------------------------------------
def page_dashboard():
    comparison = load_comparison()
    st.markdown(
        "<div class='hero'><div class='eyebrow'>Human Activity Recognition • MotionSense</div>"
        "<h1>Movement, understood.<br><span style='color:#54ddd4'>Intelligence from motion signals.</span></h1>"
        "<p>A research-grade workspace for exploring sensor data, comparing GRU architectures, "
        "and testing activity-recognition models from 225-step smartphone motion windows.</p>"
        "<div style='margin-top:1rem'><span class='hero-tag'>2-layer GRU</span><span class='hero-tag'>6 activities</span>"
        "<span class='hero-tag'>50 Hz sensor stream</span><span class='hero-tag'>225 × 3 input</span></div></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    improved = model_row(comparison, "Improved GRU")
    original = model_row(comparison, "Original GRU")
    baseline = model_row(comparison, "MLP baseline")
    if improved is not None and original is not None and baseline is not None:
        delta = (float(improved["Accuracy mean"]) - float(original["Accuracy mean"])) * 100
        k1, k2, k3, k4 = st.columns(4)
        with k1: metric_card("Top test accuracy", fmt_pct(improved["Accuracy mean"]), "Improved GRU · mean of 3 seeds")
        with k2: metric_card("Top macro F1", fmt_pct(improved["Macro F1 mean"]), "Class-balanced F1 summary")
        with k3: metric_card("Gain vs MLP", f"+{(float(improved['Accuracy mean'])-float(baseline['Accuracy mean']))*100:.2f} pp", "Absolute accuracy difference")
        with k4: metric_card("Gain vs original", f"+{delta:.2f} pp", "Improved GRU vs Original GRU")

        section_title("Performance at a glance", "Held-out MotionSense test results · average across seeds 17, 42 and 2026")
        left, right = st.columns([1.35, 1])
        with left:
            plot_df = comparison[comparison["Model"].isin(MODELS)].copy()
            plot_df["Accuracy %"] = plot_df["Accuracy mean"] * 100
            plot_df["Std %"] = plot_df["Accuracy std"] * 100
            fig = px.bar(plot_df, x="Model", y="Accuracy %", error_y="Std %", color="Model",
                         color_discrete_map={"MLP baseline":"#6482a8", "Original GRU":"#5b9ad8", "Improved GRU":"#39c9ba"},
                         text=plot_df["Accuracy %"].map(lambda x: f"{x:.2f}%"), title="Test accuracy · mean ± standard deviation")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(range=[88, 100], ticksuffix="%")
            st.plotly_chart(plotly_dark(fig, 390), use_container_width=True)
        with right:
            f1_df = plot_df[["Model", "Macro F1 mean", "Weighted F1 mean"]].melt("Model", var_name="Metric", value_name="Score")
            f1_df["Score %"] = f1_df["Score"] * 100
            fig = px.bar(f1_df, x="Model", y="Score %", color="Metric", barmode="group",
                         color_discrete_sequence=["#55d6cc", "#8da9fa"], title="F1-score comparison")
            fig.update_yaxes(range=[85, 100], ticksuffix="%")
            st.plotly_chart(plotly_dark(fig, 390), use_container_width=True)
    else:
        st.warning("The comparison table is missing. Restore results/figures/comparison_table.csv to populate the dashboard.")

    st.markdown("<div class='section-head'><h2>Workspace health</h2><div class='small-muted'>Local data and model artifacts detected in this workspace</div></div>", unsafe_allow_html=True)
    status = local_artifact_status()
    cols = st.columns(len(status))
    for col, (name, present) in zip(cols, status.items()):
        with col:
            pill = "Ready" if present else "Not included"
            css = "ok" if present else "missing"
            st.markdown(f"<div class='panel' style='padding:.85rem;min-height:94px'><div class='small-muted'>{name}</div><div style='margin-top:.55rem'><span class='status-pill {css}'>{pill}</span></div></div>", unsafe_allow_html=True)
    st.caption("The workspace includes trained checkpoints, processed windows, a training scaler, and a label encoder. Raw recordings are only needed to rebuild the processed dataset.")

    left, right = st.columns([1, 1])
    with left:
        section_title("The experiment", "Paper-inspired reproduction plus a dropout-based improvement")
        st.markdown("""
        <div class='panel'>
        <b>Original GRU</b><br><span class='small-muted'>GRU(32, return_sequences=True) → GRU(32) → Dense(6, softmax)</span>
        <hr><b>Improved GRU</b><br><span class='small-muted'>Same stacked GRU with classifier-side Dropout(0.20)</span>
        <hr><b>MLP baseline</b><br><span class='small-muted'>Flatten(225×3) → Dense(128) → Dense(64) → Dense(6)</span>
        </div>""", unsafe_allow_html=True)
    with right:
        section_title("Research integrity", "Read the dataset label before interpreting headline numbers")
        st.markdown("""
        <div class='panel'>
        <div class='status-pill info-pill'>Important distinction</div>
        <p style='margin-top:.7rem'>The published paper reports <b>97.08% on WISDM</b>. The three models in this workspace are evaluated on <b>MotionSense</b>. These scores are not a like-for-like benchmark because the datasets differ.</p>
        <p class='small-muted'>The dashboard uses the test means stored in the supplied experiment artifacts. It does not retrain or independently verify the saved experiments.</p>
        </div>""", unsafe_allow_html=True)


def page_results():
    section_title("Results & model intelligence", "Three-seed analysis across the held-out MotionSense test split")
    comparison = load_comparison()
    seeds = load_per_seed()
    if comparison.empty:
        st.error("Comparison results not found.")
        return

    section_title("Paper comparison & interpretation", "Supplementary single-test-run and 5-fold CV figures supplied for interpretation")
    st.info(
        "The comparison below is a separate analysis from the three-seed MotionSense results loaded from this workspace. "
        "It is presented as supplied and should not be read as a recalculation of the tables and charts below."
    )
    a1, a2, a3 = st.columns(3)
    with a1:
        metric_card("Test accuracy gain", "+1.05 pp", "Improved 97.00% · Original 95.95%")
    with a2:
        metric_card("Test macro F1 gain", "+1.8 pp", "Improved 95.7% · Original 93.9%")
    with a3:
        metric_card("5-fold CV accuracy gain", "+0.98 pp", "Improved 97.80% · Original 96.82%")

    paper_comparison = pd.DataFrame([
        {"Evaluation": "Test · Original GRU", "Accuracy": "95.95%", "Macro F1": "93.9%", "Weighted F1": "—", "Reading": "About 1.1 pp below the paper on accuracy."},
        {"Evaluation": "Test · Improved GRU", "Accuracy": "97.00%", "Macro F1": "95.7%", "Weighted F1": "97.04%", "Reading": "1.05 pp above Original; 0.08 pp below the paper's 97.08% accuracy."},
        {"Evaluation": "Test · Published paper", "Accuracy": "97.08%", "Macro F1": "—", "Weighted F1": "97.10%", "Reading": "Paper recall is 97.09%; likely weighted, not macro."},
        {"Evaluation": "5-fold CV · Original GRU", "Accuracy": "96.82%", "Macro F1": "—", "Weighted F1": "—", "Reading": "Improved wins 4 of 5 folds; Original wins fold 2 (97.73% vs 97.47%)."},
        {"Evaluation": "5-fold CV · Improved GRU", "Accuracy": "97.80%", "Macro F1": "—", "Weighted F1": "97.80%", "Reading": "0.17 pp below paper CV accuracy; lower fold variance than Original."},
        {"Evaluation": "5-fold CV · Published paper", "Accuracy": "97.97%", "Macro F1": "—", "Weighted F1": "97.91%", "Reading": "The 0.17 pp accuracy gap is within the paper's reported ±0.47% spread."},
    ])
    st.dataframe(paper_comparison, use_container_width=True, hide_index=True)
    st.caption(
        "pp = percentage points. The paper comparison is a tie at best: both Improved-vs-paper accuracy gaps "
        "(0.08 pp test, 0.17 pp CV) are within the paper's ±0.47% spread. The Original GRU is about 1.1 pp "
        "below the paper on both test and CV, so the gain partly recovers that reproduction gap."
    )

    with st.expander("Why weighted metrics matter"):
        st.markdown(
            "The paper's reported recall (97.09%) is nearly identical to its accuracy (97.08%); the supplied "
            "analysis identifies this as **weighted**, rather than macro, averaging. Comparing your macro scores directly "
            "with the paper's weighted scores understates the comparison by roughly 1–2 points. The weighted "
            "F1 values shown above are 97.04% vs 97.10% on the test set and 97.80% vs 97.91% in CV "
            "(Improved GRU vs paper)."
        )
    with st.expander("Interpret test loss with care"):
        st.markdown(
            "The Improved test loss (0.081) looks lower than the paper's 0.221, but the evaluation pipelines "
            "differ. Treat these losses as **not directly comparable** and do not use them to claim an improvement."
        )

    section_title("Limitations & next validation steps", "Important context before making an improvement or generalization claim")
    caveat_left, caveat_right = st.columns(2)
    with caveat_left:
        st.markdown(
            """
            <div class='panel'>
            <b>01 · Windowing may differ</b>
            <p class='small-muted'>The paper's confusion matrix has about 10,900 test samples, implying roughly 55,000 windows. This is an inference, not stated by the paper. Your 11,840 windows are non-overlapping; the paper may use heavily overlapping windows, which can inflate scores through near-duplicate train/test samples. The results are not directly equivalent.</p>
            <hr><b>02 · No subject-independent evaluation</b>
            <p class='small-muted'>Both splits are random by window, so the same participant can appear in training and test data. These results do not establish generalization to unseen people. A leave-subjects-out evaluation, such as GroupKFold grouped by user, would be more informative.</p>
            <hr><b>03 · CV may be optimistic</b>
            <p class='small-muted'>Early stopping and best-weight restoration use the same fold that is reported for evaluation. This affects both models, but can make absolute CV scores optimistic.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with caveat_right:
        st.markdown(
            """
            <div class='panel'>
            <b>04 · One test seed</b>
            <p class='small-muted'>The 1.05 pp accuracy gap represents about 25 windows out of 2,368. CV supports the result, but repeating the test run across seeds or using a paired test over folds would strengthen the evidence.</p>
            <hr><b>05 · Multiple changes are confounded</b>
            <p class='small-muted'>Improved changes width (64 units), adds dropout, and adds a dense layer at the same time. A small ablation study is needed to identify which change contributes to the gain.</p>
            <hr><b>06 · Reproduction gap remains</b>
            <p class='small-muted'>The Original GRU is about 1.1 pp below the paper on test and CV. The Improved model's gain therefore partly recovers the gap; it does not by itself establish a better-than-paper result.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    show = comparison[comparison["Model"].isin(MODELS)].copy()
    columns = ["Model", "Dataset", "Runs", "Accuracy mean", "Accuracy std", "Macro F1 mean", "Macro F1 std", "Weighted F1 mean", "Weighted F1 std", "Balanced accuracy mean", "Macro ROC-AUC mean", "MCC mean"]
    st.dataframe(show[[c for c in columns if c in show.columns]].style.format({c: "{:.4f}" for c in columns if c.endswith("mean") or c.endswith("std")}), use_container_width=True, hide_index=True)
    st.download_button("⬇ Download comparison CSV", show.to_csv(index=False).encode("utf-8"), "motionsense_model_comparison.csv", "text/csv")

    section_title("Stability across random seeds")
    if not seeds.empty:
        seeds = seeds.copy()
        model_labels = {"baseline": "MLP baseline", "original_gru": "Original GRU", "improved_gru": "Improved GRU"}
        seeds["model_label"] = seeds["model"].map(model_labels).fillna(seeds["model"])
        seeds["seed_label"] = seeds["seed"].map(lambda value: f"Seed {value}")
        seeds["accuracy_pct"] = seeds["accuracy"] * 100
        fig = px.line(seeds, x="seed_label", y="accuracy_pct", color="model_label", markers=True,
                      labels={"model_label": "Model", "seed_label": "Training seed", "accuracy_pct": "Accuracy (%)"},
                      color_discrete_map={"MLP baseline":"#6482a8", "Original GRU":"#5b9ad8", "Improved GRU":"#39c9ba"},
                      title="Individual test accuracy by seed")
        fig.update_yaxes(ticksuffix="%", range=[90, 100])
        st.plotly_chart(plotly_dark(fig, 380), use_container_width=True)
        seed_display = seeds[["model_label", "seed_label", "accuracy", "macro_f1", "weighted_f1", "test_loss"]].copy()
        seed_display = seed_display.rename(columns={"model_label": "Model", "seed_label": "Seed", "accuracy": "Accuracy", "macro_f1": "Macro F1", "weighted_f1": "Weighted F1", "test_loss": "Test loss"})
        for col in ["Accuracy", "Macro F1", "Weighted F1"]:
            seed_display[col] = seed_display[col].map(lambda x: f"{x*100:.2f}%")
        st.dataframe(seed_display, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download per-seed results", seeds.to_csv(index=False).encode("utf-8"), "per_seed_test_results.csv", "text/csv")
    else:
        st.info("Per-seed results were not found.")

    section_title("Per-class performance")
    per_class = load_per_class()
    if not per_class.empty:
        selected_metric = st.selectbox("Metric", ["f1", "precision", "recall", "specificity", "roc_auc", "average_precision"], index=0)
        pc = per_class[["class", "model", selected_metric]].copy()
        pc["class"] = pc["class"].astype(str).map(lambda x: ACTIVITY_CODE_NAMES.get(x.lower(), x.title()))
        pc["score_pct"] = pc[selected_metric] * 100
        fig = px.bar(pc, x="class", y="score_pct", color="model", barmode="group",
                     labels={"class": "Activity", "model": "Model", "score_pct": f"{selected_metric.replace('_', ' ').title()} (%)"},
                     color_discrete_map={"MLP baseline":"#6482a8", "Original GRU":"#5b9ad8", "Improved GRU":"#39c9ba"},
                     title=f"Per-class {selected_metric.replace('_',' ')}")
        fig.update_yaxes(ticksuffix="%", range=[0, 100])
        st.plotly_chart(plotly_dark(fig, 390), use_container_width=True)
        st.dataframe(pc.pivot(index="class", columns="model", values=selected_metric).style.format("{:.3f}"), use_container_width=True)

    section_title("Experiment artifacts", "Browse the saved figures and reports generated by the three-seed evaluation.")
    artifact_tabs = st.tabs(["Model comparison", "Confusion matrices", "F1 heatmap", "Training curves", "Participants"])
    img_map = {
        "Model comparison": "model_comparison.png",
        "Confusion matrices": "confusion_matrices_comparison.png",
        "F1 heatmap": "per_class_f1_heatmap.png",
        "Training curves": "training_validation_curves.png",
        "Participants": "per_participant_accuracy.png",
    }
    for tab, (label, filename) in zip(artifact_tabs, img_map.items()):
        with tab:
            path = FIGURES / filename
            if path.exists():
                st.image(str(path), caption=filename.replace("_", " ").removesuffix(".png").title(), use_container_width=True)
            else:
                st.info(f"{filename} is not available in this package.")

    section_title("Confusion matrix explorer", "View every saved aggregate and per-seed matrix. Rows are actual activities; columns are model predictions.")
    model_dirs = {
        "MLP baseline": "baseline",
        "Original GRU": "original_gru",
        "Improved GRU": "improved_gru",
    }
    confusion_options = {}
    for model_name, folder in model_dirs.items():
        model_dir = RESULTS / folder
        aggregate_png = model_dir / "confusion_matrix_all_seeds.png"
        aggregate_csv = model_dir / "confusion_matrix_all_seeds.csv"
        if aggregate_png.exists() or aggregate_csv.exists():
            confusion_options[f"{model_name} · All seeds"] = (aggregate_png, aggregate_csv)
        for seed_dir in sorted(model_dir.glob("seed_*")):
            matrix_png = seed_dir / "confusion_matrix.png"
            matrix_csv = seed_dir / "confusion_matrix.csv"
            if matrix_png.exists() or matrix_csv.exists():
                confusion_options[f"{model_name} · {seed_dir.name.replace('seed_', 'Seed ')}"] = (matrix_png, matrix_csv)

    st.caption(f"{len(confusion_options)} confusion-matrix views found across all architectures and seeds.")
    if confusion_options:
        matrix_choice = st.selectbox("Choose a model and evaluation run", list(confusion_options), key="confusion_matrix_choice")
        matrix_png, matrix_csv = confusion_options[matrix_choice]
        if matrix_csv.exists():
            matrix = pd.read_csv(matrix_csv, index_col=0)
            matrix.index = [ACTIVITY_CODE_NAMES.get(str(label).lower(), str(label).title()) for label in matrix.index]
            matrix.columns = [ACTIVITY_CODE_NAMES.get(str(label).lower(), str(label).title()) for label in matrix.columns]
            matrix.index.name = "Actual"
            matrix.columns.name = "Predicted"
            matrix_view = st.radio(
                "Show matrix values as",
                ["Counts", "Row-normalized (%)"],
                horizontal=True,
                key="confusion_matrix_view",
                help="Row normalization shows the share of each actual activity predicted as each class.",
            )
            if matrix_view == "Row-normalized (%)":
                row_totals = matrix.sum(axis=1).replace(0, np.nan)
                display_matrix = matrix.div(row_totals, axis=0).fillna(0) * 100
                colorbar_title = "Percent"
                cell_text = [[f"{value:.1f}%" for value in row] for row in display_matrix.to_numpy()]
                table_format = "{:.1f}%"
                file_suffix = "row_percent"
            else:
                display_matrix = matrix
                colorbar_title = "Samples"
                cell_text = [[f"{value:,.0f}" for value in row] for row in display_matrix.to_numpy()]
                table_format = "{:,.0f}"
                file_suffix = "counts"

            fig = go.Figure(go.Heatmap(
                z=display_matrix.to_numpy(),
                x=display_matrix.columns.tolist(),
                y=display_matrix.index.tolist(),
                text=cell_text,
                texttemplate="%{text}",
                colorscale="Blues",
                colorbar={"title": colorbar_title},
                hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Value: %{z}<extra></extra>",
            ))
            fig.update_layout(
                title=matrix_choice,
                xaxis_title="Predicted activity",
                yaxis_title="Actual activity",
                height=500,
            )
            st.plotly_chart(plotly_dark(fig, 500), use_container_width=True)
            st.dataframe(display_matrix.style.format(table_format), use_container_width=True)
            st.download_button(
                f"Download {file_suffix.replace('_', ' ')} CSV",
                display_matrix.to_csv(index=True).encode("utf-8"),
                f"{matrix_choice.lower().replace(' · ', '_').replace(' ', '_')}_{file_suffix}.csv",
                "text/csv",
                key="download_" + matrix_choice.replace(" ", "_").replace("·", "_") + "_" + file_suffix,
            )
            with st.expander("View the saved report image"):
                if matrix_png.exists():
                    st.image(str(matrix_png), caption=f"{matrix_choice} · saved count image", use_container_width=True)
                else:
                    st.info(f"Saved image {matrix_png.name} is not available; the matrix data is still viewable above.")
        else:
            st.warning(f"Matrix data file {matrix_csv.name} is missing; the saved image may still be available below.")
            if matrix_png.exists():
                st.image(str(matrix_png), caption=matrix_choice, use_container_width=True)
    else:
        st.error("No confusion-matrix images or data files were found in results/.")

    confusions = load_top_confusions()
    if not confusions.empty:
        section_title("Most frequent confusions", "Errors are shown from the aggregated experiment artifacts")
        model_choice = st.selectbox("Model error profile", confusions["model"].dropna().unique().tolist())
        cdf = confusions[confusions["model"] == model_choice].copy()
        st.dataframe(cdf, use_container_width=True, hide_index=True)


def page_sensor_lab():
    section_title("Sensor laboratory", "Inspect an incoming motion trace before sending it to a model")
    st.markdown("<div class='panel'><b>Expected signal schema</b><p class='small-muted'>Three numeric channels · 50 Hz sampling in the MotionSense protocol · model window length 225 samples (about 4.5 seconds).</p><code>userAcceleration.x · userAcceleration.y · userAcceleration.z</code></div>", unsafe_allow_html=True)
    upload = st.file_uploader("Upload a sensor CSV", type=["csv"], key="sensor_lab_csv", help="CSV must include the three userAcceleration axes or x, y, z columns.")
    if upload is None:
        st.info("Upload a CSV to inspect its channels, statistics, and signal quality. No trained model is needed for this page.")
        return
    try:
        frame = parse_sensor_csv(upload)
    except Exception as exc:
        st.error(str(exc))
        return
    st.success(f"Valid sensor sequence loaded: {len(frame)} rows × 3 features. The most recent 225 samples are selected for model inference.")
    c1, c2, c3 = st.columns(3)
    for col, feature in zip([c1, c2, c3], FEATURES):
        with col:
            metric_card(feature.split(".")[-1].upper() + " AXIS", f"{frame[feature].std():.4f}", f"mean {frame[feature].mean():.4f} · std dev")
    long = frame.reset_index(names="sample").melt(id_vars="sample", var_name="channel", value_name="acceleration")
    fig = px.line(long, x="sample", y="acceleration", color="channel", title="Three-axis acceleration · selected 225-sample window",
                  color_discrete_sequence=["#39c9ba", "#5b9ad8", "#f1b45b"])
    st.plotly_chart(plotly_dark(fig, 440), use_container_width=True)
    st.markdown("**Descriptive statistics**")
    st.dataframe(frame.describe().T, use_container_width=True)
    st.download_button("⬇ Download selected 225-row window", frame.to_csv(index=False).encode("utf-8"), "sensor_window_225.csv", "text/csv")


def page_prediction():
    section_title("Live activity prediction", "Try a bundled example or analyze your own sensor data with a trained checkpoint.")

    model_folders = {
        "Improved GRU": "improved_gru",
        "Original GRU": "original_gru",
        "MLP baseline": "baseline",
    }
    available_models = {
        label: sorted((RESULTS / folder).glob("seed_*/*.keras"))
        for label, folder in model_folders.items()
    }
    available_models = {label: paths for label, paths in available_models.items() if paths}

    with st.expander("1 · Choose a model", expanded=True):
        if not available_models:
            st.error("No trained .keras checkpoints were found under the results folder.")
            return
        model_choice = st.selectbox("Model", list(available_models), key="predict_model_choice")
        seed_options = {
            path.parent.name.replace("seed_", "Seed "): path
            for path in available_models[model_choice]
        }
        seed_choice = st.selectbox("Training seed", list(seed_options), key="predict_seed_choice")
        model_path = seed_options[seed_choice]

        metric_path = model_path.parent / "metrics.json"
        if metric_path.exists():
            metrics = json.loads(metric_path.read_text(encoding="utf-8"))
            c1, c2, c3 = st.columns(3)
            accuracy = metrics.get("best_val_accuracy", metrics.get("val_accuracy"))
            macro_f1 = metrics.get("best_val_macro_f1")
            val_loss = metrics.get("best_val_loss", metrics.get("val_loss"))
            c1.metric("Validation accuracy", fmt_pct(accuracy))
            c2.metric("Validation macro F1", fmt_pct(macro_f1))
            c3.metric("Validation loss", f"{val_loss:.4f}" if val_loss is not None else "—")
            st.caption("Validation metrics are shown for checkpoint selection; held-out test results are summarized on the Results page.")
        if (DATA_DIR / "scaler.joblib").exists() and (DATA_DIR / "label_encoder.joblib").exists():
            st.success("Checkpoint, training scaler, and label encoder are ready.")
        else:
            st.warning("The selected checkpoint is available, but one or more preprocessing artifacts are missing.")

    with st.expander("2 · Choose sensor data", expanded=True):
        source_choice = st.radio(
            "How would you like to try a prediction?",
            ["Try a bundled demo", "Upload my own data"],
            horizontal=True,
        )
        sensor_bytes = None
        input_kind = "Raw sensor CSV"
        reference_label = None
        if source_choice == "Try a bundled demo":
            demo_recordings = available_demo_recordings()
            if demo_recordings:
                demo_activity = st.selectbox("Example activity", list(demo_recordings), key="prediction_demo_activity")
                sensor_bytes, participant_id, trial_id, start_sample, end_sample = demo_recordings[demo_activity]
                reference_label = demo_activity
                source_label = f"Held-out test window · {demo_activity}"
                st.info(
                    f"Using a real held-out test window labelled **{demo_activity}** "
                    f"(participant {participant_id}, trial {trial_id}, samples {start_sample}–{end_sample}). "
                    "This example shows model behavior; its prediction may differ from the dataset label."
                )
                st.download_button(
                    "Download this 225-sample window",
                    sensor_bytes,
                    f"motionsense_test_window_{demo_activity.lower()}.csv",
                    "text/csv",
                    key="download_demo_" + demo_activity,
                )
            else:
                source_label = "Bundled demo"
                st.warning("No bundled MotionSense recordings were found. Choose “Upload my own data” to continue.")
        else:
            input_kind = st.radio(
                "Input format",
                ["Raw sensor CSV", "Pre-normalized .npy window"],
                horizontal=True,
            )
            sensor_file = st.file_uploader(
                "Choose a sensor file",
                type=["csv"] if input_kind == "Raw sensor CSV" else ["npy"],
                key="prediction_sensor",
                help="CSV needs at least 225 rows and the three acceleration axes. NumPy input must have shape (225, 3).",
            )
            sensor_bytes = sensor_file.getvalue() if sensor_file is not None else None
            source_label = sensor_file.name if sensor_file is not None else "Uploaded sensor file"
            if input_kind == "Raw sensor CSV":
                st.caption("Accepted columns: userAcceleration.x/y/z or the short names x/y/z. The latest 225 rows are used and normalized with the bundled training scaler.")
            else:
                st.caption("Use exactly 225 rows × 3 columns, already normalized with this project's training scaler.")

    prepared_window = None
    if sensor_bytes is not None:
        try:
            prepared_window = build_input_window(sensor_bytes, input_kind, DATA_DIR / "scaler.joblib")
            if input_kind == "Raw sensor CSV":
                st.success("Input checked: 225 valid sensor samples are ready for prediction.")
            else:
                st.success("Input checked: the normalized 225 × 3 window is ready for prediction.")
        except Exception as exc:
            st.error(f"Please check the sensor input: {exc}")

    input_fingerprint = hashlib.sha256(sensor_bytes).hexdigest() if sensor_bytes is not None else None
    prediction_context = (str(model_path), input_kind, source_label, input_fingerprint)
    if st.session_state.get("prediction_context") != prediction_context:
        st.session_state.pop("last_prediction", None)
        st.session_state["prediction_context"] = prediction_context
    can_predict = prepared_window is not None
    if not can_predict:
        st.caption("Choose a demo or provide valid sensor data. The selected model and seed are shown above.")
    if st.button("Run activity prediction", disabled=not can_predict, use_container_width=True):
        try:
            probs, digest = run_prediction(model_path.read_bytes(), prepared_window, model_path.suffix)
            names = CLASS_NAMES
            if (DATA_DIR / "label_encoder.joblib").exists():
                import joblib
                enc = joblib.load(DATA_DIR / "label_encoder.joblib")
                names = [ACTIVITY_CODE_NAMES.get(str(x).lower(), str(x).title()) for x in enc.classes_.tolist()]
            if len(names) != len(probs):
                raise ValueError("The provided label encoder does not contain exactly 6 activity labels.")
            order = np.argsort(probs)[::-1]
            best_idx = int(order[0])
            st.session_state["last_prediction"] = {
                "activity": names[best_idx],
                "confidence": float(probs[best_idx]),
                "probabilities": {names[i]: float(probs[i]) for i in range(len(names))},
                "model_hash": digest,
                "model": model_choice,
                "seed": seed_choice,
                "input_source": source_label,
                "reference_label": reference_label,
            }
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
    result = st.session_state.get("last_prediction")
    if result:
        st.markdown("---")
        section_title("Prediction result", "Model output for the selected 225-sample window.")
        c1, c2 = st.columns([1, 1.4])
        with c1:
            metric_card("Predicted activity", result["activity"], f"Confidence · {result['confidence']*100:.2f}%")
            st.caption(f"Model: {result['model']} · {result['seed']}")
            st.caption(f"Input: {result['input_source']}")
            st.caption(f"Checkpoint fingerprint: {result['model_hash']}")
            if result.get("reference_label"):
                if result["activity"] == result["reference_label"]:
                    st.success(f"Prediction matches the sample's dataset label: {result['reference_label']}.")
                else:
                    st.warning(f"Sample dataset label: {result['reference_label']}. This model predicted {result['activity']}.")
            st.caption("Confidence is the model's score, not a calibrated probability. Use for research and exploration, not safety-critical decisions.")
        with c2:
            p = pd.DataFrame({"Activity": list(result["probabilities"].keys()), "Probability": list(result["probabilities"].values())})
            p["Probability %"] = p["Probability"] * 100
            top_three = p.nlargest(3, "Probability %").sort_values("Probability %")
            st.markdown("**Top three matches**")
            st.dataframe(
                top_three[["Activity", "Probability %"]].style.format({"Probability %": "{:.1f}%"}),
                use_container_width=True,
                hide_index=True,
            )
            fig = px.bar(p.sort_values("Probability %"), x="Probability %", y="Activity", orientation="h", text=p["Probability %"].map(lambda x: f"{x:.1f}%"), title="Scores across all activities", color="Activity", color_discrete_map=CLASS_COLORS)
            fig.update_layout(showlegend=False)
            fig.update_xaxes(range=[0, 100], ticksuffix="%")
            st.plotly_chart(plotly_dark(fig, 350), use_container_width=True)
        st.download_button("⬇ Export prediction JSON", json.dumps(result, indent=2).encode("utf-8"), "activity_prediction.json", "application/json")


def page_copilot():
    section_title("MotionSense Copilot", "Ask questions about the codebase, model design, preprocessing, and recorded experiment results")
    st.markdown("<div class='panel'><b>Grounded by your repository</b><p class='small-muted'>The assistant retrieves relevant project files and result tables first. When Ollama is available locally, it can generate a conversational answer using those retrieved passages. Without Ollama, it falls back to source-grounded retrieval and shows the matching excerpts.</p></div>", unsafe_allow_html=True)
    if "copilot_history" not in st.session_state:
        st.session_state.copilot_history = [{"role": "assistant", "content": "Hi! I’m your MotionSense project copilot. Ask me to explain the preprocessing pipeline, GRU architecture, dropout improvement, evaluation metrics, or any result saved in this repository."}]
    for message in st.session_state.copilot_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    st.markdown("**Try asking**")
    prompts = ["Explain the preprocessing pipeline", "What exactly changed in Improved GRU?", "Compare the three models using test results", "Why can't we compare WISDM and MotionSense directly?"]
    pcols = st.columns(4)
    selected_prompt = None
    for col, prompt in zip(pcols, prompts):
        with col:
            if st.button(prompt, key="prompt_" + str(prompts.index(prompt))):
                selected_prompt = prompt
    question = st.chat_input("Ask about the project…") or selected_prompt
    if question:
        st.session_state.copilot_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        docs = retrieve_context(question)
        host = st.session_state.get("ollama_host", "http://localhost:11434")
        model_name = st.session_state.get("ollama_model", "llama3.2")
        mode = st.session_state.get("copilot_mode", "Auto · Ollama if available")
        answer = None
        if mode != "Repository retrieval only":
            try:
                # Ollama availability check uses its local tags endpoint.
                available = requests.get(host.rstrip("/") + "/api/tags", timeout=2).ok
                if available:
                    with st.spinner(f"Thinking with local model {model_name}…"):
                        answer = ask_ollama(question, docs, host, model_name, st.session_state.copilot_history[:-1])
                elif mode == "Ollama required":
                    answer = "Ollama is not reachable. Start Ollama locally, pull the selected model, or switch to repository retrieval mode."
            except Exception as exc:
                if mode == "Ollama required":
                    answer = f"Could not reach Ollama: {exc}"
        if answer is None:
            answer = local_answer(question, docs)
        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.copilot_history.append({"role": "assistant", "content": answer})


def page_methodology():
    section_title("Methodology & model studio", "The documented experiment design and reproducible commands")
    st.markdown("""
    <div class='panel'><div class='eyebrow'>Input specification</div><h3 style='margin:.4rem 0'>225 time steps × 3 acceleration channels</h3>
    <p class='small-muted'>At 50 Hz, each input window represents approximately 4.5 seconds. The three channels are userAcceleration.x, userAcceleration.y and userAcceleration.z.</p></div>
    """, unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Window length", "225", "time steps")
    with c2: metric_card("Sampling rate", "50 Hz", "dataset documentation")
    with c3: metric_card("GRU units", "32 + 32", "stacked recurrent layers")
    with c4: metric_card("Dropout", "0.20", "improved classifier head")

    section_title("Preprocessing protocol")
    steps = [
        ("01", "Load original recordings", "Read A_DeviceMotion_data folders and sub_*.csv files."),
        ("02", "Keep the selected channels", "Extract the three userAcceleration axes; retain participant, activity, trial and sample-order metadata."),
        ("03", "Chronological split", "Split each participant/activity/trial sequence into 70% train, 15% validation and 15% test."),
        ("04", "Fit training-only scaler", "Fit StandardScaler on training rows only, then transform the validation and test portions."),
        ("05", "Build boundary-safe windows", "Create 225-sample windows separately inside each group and split; never cross boundaries."),
    ]
    for number, title, desc in steps:
        st.markdown(f"<div class='panel' style='display:flex;gap:1rem;align-items:flex-start;margin:.5rem 0'><div style='font-family:Space Grotesk;font-size:1.4rem;color:#4de0d2;font-weight:700'>{number}</div><div><b>{title}</b><div class='small-muted'>{desc}</div></div></div>", unsafe_allow_html=True)

    section_title("Reproduce the pipeline", "Run these from the project root after downloading the dataset")
    st.code("""# 1) Install core project and deep-learning dependencies
python -m pip install -r requirements.txt
python -m pip install -r requirements-ml.txt

# 2) Prepare MotionSense windows
python src/preprocessing.py --raw-root dataset/raw/MotionSense/A_DeviceMotion_data

# 3) Train the original and improved GRU across three seeds
python src/train.py --models original_gru improved_gru --seeds 17 42 2026

# 4) Train the MLP baseline
python src/baseline.py

# 5) Evaluate the held-out test set after model selection is frozen
python src/evaluation.py
""", language="bash")
    section_title("Model architecture")
    arch1, arch2 = st.columns(2)
    with arch1:
        p = ROOT / "original_gru_architecture.svg"
        render_svg(p, "Original two-layer GRU")
    with arch2:
        p = ROOT / "improved_gru_architecture.svg"
        render_svg(p, "Improved GRU with classifier-side dropout")

    with st.expander("Training configuration"):
        st.json({"input_shape": [225, 3], "classes": 6, "GRU_units": [32, 32], "optimizer": "Adam", "learning_rate": 0.0025, "batch_size": 64, "maximum_epochs": 50, "early_stopping": "val_loss, patience=10", "seeds": [17, 42, 2026], "improved_dropout": 0.20, "test_set_used_for_model_selection": False})
    st.success("Raw recordings, processed arrays, scaler, label encoder, and trained checkpoints are present in this workspace. The commands above can reproduce preprocessing, training, and evaluation.")


def page_about():
    section_title("Project guide & data readiness", "Everything needed to understand what is included and what remains external")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("""
        <div class='panel'><h3>What this project does</h3>
        <p>Recognizes six human activities from smartphone motion signals using a paper-inspired stacked GRU. The project compares an MLP baseline, an Original GRU, and an Improved GRU with Dropout(0.20).</p>
        <h3>Activity classes</h3><p class='small-muted'>Downstairs · Jogging · Sitting · Standing · Upstairs · Walking</p>
        <h3>Dataset provenance</h3><p class='small-muted'>MotionSense smartphone sensor dataset. The accompanying paper's headline score is on WISDM, a different dataset.</p></div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("<div class='panel'><h3>Available in this workspace</h3><ul><li>Original Python training and preprocessing code</li><li>Raw MotionSense recordings and processed train/validation/test windows</li><li>Training scaler and label encoder</li><li>Three architectures, each with checkpoints for seeds 17, 42, and 2026</li><li>Aggregate metrics, per-seed reports, and confusion matrices</li><li>Interactive Streamlit dashboard and Copilot</li></ul></div>", unsafe_allow_html=True)
    section_title("Artifact checklist")
    status = local_artifact_status()
    for name, present in status.items():
        icon = "✅" if present else "⚠️"
        st.write(f"{icon} **{name}:** {'Available' if present else 'Missing from this workspace'}")
    st.markdown("""<div class='panel'><b>Recommended dataset placement</b><pre>dataset/
└── raw/
    └── MotionSense/
        └── A_DeviceMotion_data/
            ├── dws_1/sub_1.csv
            ├── ups_1/sub_1.csv
            └── ...</pre></div>""", unsafe_allow_html=True)


def page_project_report():
    section_title("Deep Learning Project Report", "Formal report, team contributions, methodology, and submission checklist")
    report_pdf = ROOT / "report" / "Deep_Learning_Project_Report.pdf"
    report_md = ROOT / "PROJECT_REPORT.md"

    c1, c2 = st.columns([1.35, 1])
    with c1:
        st.markdown(
            "<div class='panel'><div class='eyebrow'>Official project document</div>"
            "<h3 style='margin:.4rem 0'>Human Activity Recognition Using a Paper-Inspired GRU</h3>"
            "<p class='small-muted'>A complete report covering the paper, MotionSense dataset, preprocessing, "
            "original/baseline/improved models, scientific limitations, results, and seven-member responsibilities.</p></div>",
            unsafe_allow_html=True,
        )
    with c2:
        if report_pdf.exists():
            st.download_button(
                "⬇ Download report PDF",
                report_pdf.read_bytes(),
                "Deep_Learning_Project_Report.pdf",
                "application/pdf",
                use_container_width=True,
            )
        else:
            st.warning("Run `python generate_report_pdf.py` to generate the PDF report.")

    if report_pdf.exists():
        st.caption("PDF report generated and ready for download.")

    if report_md.exists():
        st.markdown(report_md.read_text(encoding="utf-8"))
    else:
        st.error("PROJECT_REPORT.md was not found.")


# -----------------------------------------------------------------------------
# Sidebar navigation and app shell
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div style='display:flex;gap:.7rem;align-items:center;margin:.3rem 0 1rem 0'><div style='font-size:1.8rem'>◈</div><div><div style='font-family:Space Grotesk;font-size:1.02rem;font-weight:700;color:#f2f7ff'>MOTION<span style='color:#4de0d2'>SENSE</span></div><div style='font-size:.65rem;letter-spacing:.15em;color:#829bb5'>INTELLIGENCE STUDIO</div></div></div>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>Workspace</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Overview", "Project Report", "Results & Explainability", "Sensor Lab", "Live Prediction", "AI Copilot", "Methodology & Studio", "Project Guide"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    with st.expander("AI connection", expanded=False):
        st.session_state["copilot_mode"] = st.selectbox("Copilot mode", ["Auto · Ollama if available", "Repository retrieval only", "Ollama required"], index=0)
        st.session_state["ollama_host"] = st.text_input("Ollama host", value=st.session_state.get("ollama_host", "http://localhost:11434"))
        st.session_state["ollama_model"] = st.text_input("Local model", value=st.session_state.get("ollama_model", "llama3.2"))
    st.markdown("---")
    st.markdown("<div class='small-muted'>Research workspace<br>MotionSense · 6 activity classes<br>Input: 225 × 3</div>", unsafe_allow_html=True)

if page == "Overview":
    page_dashboard()
elif page == "Project Report":
    page_project_report()
elif page == "Results & Explainability":
    page_results()
elif page == "Sensor Lab":
    page_sensor_lab()
elif page == "Live Prediction":
    page_prediction()
elif page == "AI Copilot":
    page_copilot()
elif page == "Methodology & Studio":
    page_methodology()
else:
    page_about()

st.markdown("<hr><div style='text-align:center;color:#7288a3;font-size:.74rem;padding:.2rem 0 1rem'>MOTIONSENSE INTELLIGENCE STUDIO · Research results are displayed as stored in the supplied repository · Not a medical or safety-critical system</div>", unsafe_allow_html=True)
