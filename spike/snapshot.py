"""Pitcher-level P-500 snapshot for modeling.

For each (pitcher, anchor) pair, compute features from the last 500 pitches
before the anchor date. One row per pitcher. Uniform window across roles.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from features import (
    BREAKING_TYPES,
    FB_TYPES,
    SUBMARINE_THRESHOLD_DEG,
    _load_pitch_data,
)
from report2 import attach_tj_bref, build_control_sample_df
from sample import pick_full_cohort, pick_sample

CACHE = Path(__file__).resolve().parent / "cache"
SNAPSHOT_PITCHES = 500
RECENT_PITCHES = 100   # "what's happening now" window
BASELINE_PITCHES = 400  # the prior 400, used as the within-pitcher baseline
MIN_PITCHES = 200      # min before anchor to compute level snapshot
MIN_PITCHES_FOR_DELTA = 500  # need full 500 for the delta split


def _window_features(window: pd.DataFrame) -> dict:
    n = len(window)
    if n == 0:
        return {"fb_velo_mean": np.nan, "fb_velo_p95": np.nan,
                "spin_rate_mean": np.nan, "breaking_pct": np.nan,
                "pitches_per_app": np.nan}
    fb = window[window["pitch_type"].isin(FB_TYPES)]
    br = window[window["pitch_type"].isin(BREAKING_TYPES)]
    by_game = window.groupby("game_pk").size()
    return {
        "fb_velo_mean": fb["release_speed"].mean() if not fb.empty else np.nan,
        "fb_velo_p95": fb["release_speed"].quantile(0.95) if not fb.empty else np.nan,
        "spin_rate_mean": window["release_spin_rate"].mean(),
        "breaking_pct": len(br) / n,
        "pitches_per_app": by_game.mean(),
    }


def snapshot_one(mlbamid: int, anchor: pd.Timestamp) -> dict | None:
    df = _load_pitch_data(mlbamid, anchor)
    if df.empty:
        return None
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df[df["game_date"] <= anchor.normalize()]
    if len(df) < MIN_PITCHES:
        return None

    sort_cols = ["game_date"]
    for c in ("at_bat_number", "pitch_number"):
        if c in df.columns:
            sort_cols.append(c)
    df = df.sort_values(sort_cols)
    last500 = df.tail(SNAPSHOT_PITCHES)
    n = len(last500)

    fb = last500[last500["pitch_type"].isin(FB_TYPES)]
    br = last500[last500["pitch_type"].isin(BREAKING_TYPES)]
    arm_with_data = last500["arm_angle"].dropna() if "arm_angle" in last500 else pd.Series(dtype=float)
    by_game = last500.groupby("game_pk").size()

    arm_med = arm_with_data.median() if not arm_with_data.empty else np.nan
    out = {
        "pitches": n,
        "appearances": by_game.size,
        "pitches_per_app": by_game.mean(),
        "fb_velo_mean": fb["release_speed"].mean() if not fb.empty else np.nan,
        "fb_velo_p95": fb["release_speed"].quantile(0.95) if not fb.empty else np.nan,
        "fb_pct": len(fb) / n if n else np.nan,
        "breaking_pct": len(br) / n if n else np.nan,
        "spin_rate_mean": last500["release_spin_rate"].mean(),
        "extension_mean": last500["release_extension"].mean(),
        "release_pos_z_mean": last500["release_pos_z"].mean(),
        "ivb_mean": last500["pfx_z"].mean() * 12,
        "arm_angle_median": arm_med,
        "is_submarine": float(arm_med < SUBMARINE_THRESHOLD_DEG) if pd.notna(arm_med) else np.nan,
        "arm_angle_missing": float(pd.isna(arm_med)),
    }

    # Within-pitcher change features: recent (last 100) vs baseline (prior 400).
    # Only computable when the full 500-pitch window is available.
    if n >= MIN_PITCHES_FOR_DELTA:
        recent = last500.tail(RECENT_PITCHES)
        baseline = last500.iloc[-(SNAPSHOT_PITCHES):-RECENT_PITCHES]  # the 400 before the last 100
        r = _window_features(recent)
        b = _window_features(baseline)
        out["fb_velo_mean_delta"] = r["fb_velo_mean"] - b["fb_velo_mean"]
        out["fb_velo_p95_delta"] = r["fb_velo_p95"] - b["fb_velo_p95"]
        out["spin_rate_delta"] = r["spin_rate_mean"] - b["spin_rate_mean"]
        out["breaking_pct_delta"] = r["breaking_pct"] - b["breaking_pct"]
        out["pitches_per_app_delta"] = r["pitches_per_app"] - b["pitches_per_app"]
        out["delta_available"] = 1.0
    else:
        out["fb_velo_mean_delta"] = np.nan
        out["fb_velo_p95_delta"] = np.nan
        out["spin_rate_delta"] = np.nan
        out["breaking_pct_delta"] = np.nan
        out["pitches_per_app_delta"] = np.nan
        out["delta_available"] = 0.0
    return out


def build_snapshots(sample: pd.DataFrame, cohort_label: str) -> pd.DataFrame:
    rows = []
    for _, r in sample.iterrows():
        snap = snapshot_one(int(r["mlbamid_int"]), pd.Timestamp(r["surgery_date"]))
        if snap is None:
            continue
        snap["player"] = r["player"]
        snap["mlbamid"] = int(r["mlbamid_int"])
        snap["anchor"] = pd.Timestamp(r["surgery_date"])
        snap["age"] = r["age"]
        snap["role"] = r["role"]
        snap["is_multi_tj"] = bool(r.get("is_multi_tj", False))
        snap["cohort"] = cohort_label
        snap["target"] = 1 if cohort_label == "TJ" else 0
        rows.append(snap)
    return pd.DataFrame(rows)


def build_dataset(use_full: bool | None = None) -> pd.DataFrame:
    if use_full is None:
        use_full = os.environ.get("TJ_FULL_COHORT") == "1"
    pick_fn = pick_full_cohort if use_full else pick_sample
    matched_file = "matched_controls_full.parquet" if use_full else "matched_controls.parquet"

    tj_sample = attach_tj_bref(pick_fn())
    matched = pd.read_parquet(CACHE / matched_file)
    ctrl_sample = build_control_sample_df(matched)

    print(f"building snapshots: {len(tj_sample)} TJ, {len(ctrl_sample)} control")
    tj_snap = build_snapshots(tj_sample, "TJ")
    ctrl_snap = build_snapshots(ctrl_sample, "control")
    print(f"  -> {len(tj_snap)} TJ snapshots, {len(ctrl_snap)} control snapshots")
    return pd.concat([tj_snap, ctrl_snap], ignore_index=True)


if __name__ == "__main__":
    df = build_dataset()
    out = CACHE / ("snapshots_full.parquet" if os.environ.get("TJ_FULL_COHORT")=="1"
                   else "snapshots_spike.parquet")
    df.to_parquet(out, index=False)
    print(f"saved -> {out}")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:.2f}".format)
    print("\nshape:", df.shape)
    print("\nby cohort x role:")
    print(df.groupby(["cohort","role"]).size().to_string())
    print("\nmissingness:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())
