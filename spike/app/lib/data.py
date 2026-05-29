"""Shared data layer for the Streamlit app.

Centralized so each page uses the same loaders, percentile binning, and
SHAP explainers.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# Add spike/ to path so we can import the pipeline modules
SPIKE_DIR = Path(__file__).resolve().parents[2]
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

CACHE = SPIKE_DIR / "cache"


# ---- Name encoding fix ----
def fix_name(name) -> str:
    """The TJ CSV stores some names with double-escaped UTF-8 sequences
    like 'Edwin D\\xc3\\xadaz'. Re-interpret the escape sequences as bytes
    then decode as UTF-8 to get the proper Unicode string."""
    if not isinstance(name, str) or "\\x" not in name:
        return name
    try:
        as_bytes = name.encode("latin-1").decode("unicode-escape").encode("latin-1")
        return as_bytes.decode("utf-8")
    except (UnicodeError, ValueError):
        return name


def headshot_url(mlbamid: int) -> str:
    """MLB Statcast headshot CDN. Generic silhouette if no photo on file."""
    return (
        f"https://img.mlbstatic.com/mlb-photos/image/upload/"
        f"d_people:generic:headshot:67:current.png/"
        f"w_213,q_auto:best/v1/people/{int(mlbamid)}/headshot/67/current"
    )


# ---- Risk-band thresholds (percentile, computed within model pool) ----
BANDS = [
    ("Very High", 0.95, "#c0392b"),
    ("High",      0.85, "#e67e22"),
    ("Elevated",  0.65, "#f1c40f"),
    ("Baseline",  0.00, "#7f8c8d"),
]


def assign_band(pct: float) -> tuple[str, str]:
    for label, threshold, color in BANDS:
        if pct >= threshold:
            return label, color
    return "Baseline", "#7f8c8d"


@st.cache_data(show_spinner=False)
def load_scored_active() -> pd.DataFrame:
    """All 803 active 2025-2026 pitchers with model scores.
    Adds percentile rank and risk band within each model pool."""
    df = pd.read_parquet(CACHE / "active_pitcher_scores.parquet")
    df["player"] = df["player"].apply(fix_name)
    out = []
    for model_used, group in df.groupby("model_used"):
        g = group.copy()
        g["score_pct"] = g["score"].rank(pct=True)
        g["risk_band"] = g["score_pct"].apply(lambda p: assign_band(p)[0])
        g["band_color"] = g["score_pct"].apply(lambda p: assign_band(p)[1])
        out.append(g)
    return pd.concat(out, ignore_index=True)


@st.cache_data(show_spinner=False)
def load_training_tj1() -> pd.DataFrame:
    return pd.read_parquet(CACHE / "snapshots_full.parquet")


@st.cache_data(show_spinner=False)
def load_training_retear() -> pd.DataFrame:
    return pd.read_parquet(CACHE / "retear_dataset.parquet")


@st.cache_data(show_spinner=False)
def load_tj_history() -> pd.DataFrame:
    """All-time TJ surgery records, keyed by mlbamid.

    Reads from the pre-built tj_history.parquet (committed to the repo so
    the deployed app does not need the upstream CSV). Falls back to building
    fresh from the CSV if the parquet is missing.
    """
    parquet_path = CACHE / "tj_history.parquet"
    if parquet_path.exists():
        full = pd.read_parquet(parquet_path)
        full["mlbamid"] = full["mlbamid"].astype("Int64")
        full["surgery_date"] = pd.to_datetime(full["surgery_date"])
        full["player"] = full["player"].apply(fix_name)
        return full.dropna(subset=["mlbamid"])
    # Local-dev fallback: build from CSV
    from load_tj import load_tj
    full = load_tj()
    full = full[(full["position"] == "P") & (full["mlbamid_int"].notna())].copy()
    full["mlbamid"] = full["mlbamid_int"].astype(int)
    full["surgery_date"] = pd.to_datetime(full["surgery_date"])
    full["player"] = full["player"].apply(fix_name)
    return full[["player", "mlbamid", "surgery_date", "level",
                 "surgeon", "country", "high_school", "college"]]


@st.cache_resource(show_spinner=False)
def fit_tj1_model():
    from model import FEATURES, prepare
    from model_xgb import PARAMS
    df = pd.read_parquet(CACHE / "snapshots_full.parquet")
    df = prepare(df)
    clf = xgb.XGBClassifier(**{**PARAMS, "n_estimators": 5})
    clf.fit(df[FEATURES].astype(float).values,
            df["target"].astype(int).values, verbose=False)
    return clf, FEATURES


@st.cache_resource(show_spinner=False)
def fit_retear_model():
    from model_retear import FEATURES, prepare
    from model_xgb import PARAMS
    df = pd.read_parquet(CACHE / "retear_dataset.parquet")
    df = prepare(df)
    clf = xgb.XGBClassifier(**{**PARAMS, "n_estimators": 10})
    clf.fit(df[FEATURES].astype(float).values,
            df["target"].astype(int).values, verbose=False)
    return clf, FEATURES


@st.cache_resource(show_spinner=False)
def shap_explainer_tj1():
    import shap
    clf, features = fit_tj1_model()
    return shap.TreeExplainer(clf), features


@st.cache_resource(show_spinner=False)
def shap_explainer_retear():
    import shap
    clf, features = fit_retear_model()
    return shap.TreeExplainer(clf), features


def get_player_contributions(row: pd.Series) -> pd.DataFrame:
    """Compute SHAP contributions for one scored player."""
    if row["model_used"] == "TJ-1":
        explainer, features = shap_explainer_tj1()
    else:
        explainer, features = shap_explainer_retear()
    x = row[features].astype(float).values.reshape(1, -1)
    sv = explainer.shap_values(x)[0]
    contrib = pd.DataFrame({
        "feature": features,
        "value": row[features].astype(float).values,
        "shap": sv,
    })
    contrib["abs_shap"] = contrib["shap"].abs()
    return contrib.sort_values("abs_shap", ascending=False).reset_index(drop=True)


def cache_freshness() -> str:
    fp = CACHE / "active_pitcher_scores.parquet"
    if not fp.exists():
        return "no cache"
    mtime = datetime.fromtimestamp(fp.stat().st_mtime)
    return mtime.strftime("%Y-%m-%d %H:%M")


def feature_label(name: str) -> str:
    """Human-readable label for a feature name."""
    labels = {
        "fb_velo_p95": "FB velocity (95th pct)",
        "fb_velo_mean": "FB velocity (avg)",
        "fb_velo_p95_delta": "95th-pct velo change",
        "fb_velo_mean_delta": "Avg velo change",
        "spin_rate_mean": "Spin rate (avg)",
        "spin_rate_delta": "Spin rate change",
        "breaking_pct": "Breaking-ball usage %",
        "breaking_pct_delta": "Breaking-ball % change",
        "pitches_per_app": "Pitches per appearance",
        "pitches_per_app_delta": "Pitches/app change",
        "extension_mean": "Release extension",
        "ivb_mean": "Induced vertical break",
        "arm_angle_median": "Arm angle (median)",
        "is_submarine": "Submarine indicator",
        "arm_angle_missing": "Arm angle data missing",
        "delta_available": "Full delta window",
        "age": "Age",
        "age_at_anchor": "Age",
        "is_SP": "Starter (vs reliever)",
        "months_since_tj1": "Months since TJ-1",
    }
    return labels.get(name, name)
