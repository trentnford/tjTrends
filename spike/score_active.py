"""At-risk-today scoring: rank currently active MLB pitchers by TJ / re-tear risk.

Pipeline:
  1. Collect all pitchers with MLB activity in 2025-2026.
  2. Build their current P-500 snapshot (anchored at their most recent pitch).
  3. Look up each pitcher's TJ history from the all-time TJ list (any level).
  4. Refit both XGBoost models:
       - TJ-1 model: trained on TJ-vs-control snapshots
       - Re-tear model: trained on the expanded retear dataset
  5. Route each pitcher to the correct model based on TJ history.
  6. Output ranked watchlist + saved CSV.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from bulk_pull import load_season
from features import FB_TYPES, BREAKING_TYPES, SUBMARINE_THRESHOLD_DEG
from load_tj import load_tj
from match_controls import bref_for_season
from model import FEATURES as TJ1_FEATURES, prepare as prepare_tj1
from model_xgb import PARAMS as XGB_PARAMS
from model_retear import FEATURES as RETEAR_FEATURES, prepare as prepare_retear
from snapshot import MIN_PITCHES, MIN_PITCHES_FOR_DELTA, RECENT_PITCHES, SNAPSHOT_PITCHES, _window_features

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)
pd.set_option("display.float_format", "{:.3f}".format)

CACHE = Path(__file__).resolve().parent / "cache"
RECENT_SEASONS = [2025, 2026]
HISTORY_SEASONS = list(range(2015, 2027))  # need history for the 500-pitch window
MIN_RECENT_PITCHES = 100  # require at least this many 2025-2026 pitches for "active"


def collect_active_pitchers() -> pd.DataFrame:
    """Pitchers with MLB activity in 2025-2026, with age + role from bref."""
    parts = []
    for y in RECENT_SEASONS:
        try:
            b = bref_for_season(y)
            b["bref_year"] = y
            parts.append(b)
        except Exception as e:
            print(f"  bref {y} failed: {e}")
    bref = pd.concat(parts, ignore_index=True)
    # Pick the most recent bref record per pitcher (2026 if present, else 2025)
    bref = bref.sort_values("bref_year").drop_duplicates("mlbID", keep="last")
    bref["mlbID"] = bref["mlbID"].astype(int)
    print(f"active pitchers from bref 2025-2026: {len(bref)}")
    return bref[["Name", "mlbID", "Age", "G", "GS", "IP", "role", "bref_year"]]


def batch_load_pitches(pitcher_ids: list[int]) -> dict[int, pd.DataFrame]:
    """Load every season once, filter to requested pitchers, return per-pitcher data."""
    print(f"batch-loading {len(HISTORY_SEASONS)} seasons for {len(pitcher_ids)} pitchers...")
    by_pid: dict[int, list[pd.DataFrame]] = {pid: [] for pid in pitcher_ids}
    for y in HISTORY_SEASONS:
        try:
            df = load_season(y, pitcher_ids=pitcher_ids)
        except FileNotFoundError:
            continue
        if df.empty:
            continue
        df["game_date"] = pd.to_datetime(df["game_date"])
        for pid, g in df.groupby(df["pitcher"].astype(int)):
            if pid in by_pid:
                by_pid[pid].append(g)
        print(f"  {y}: {len(df):,} pitches")
    return {pid: pd.concat(parts, ignore_index=True)
            for pid, parts in by_pid.items() if parts}


def build_snapshot(window: pd.DataFrame, mlbamid: int) -> dict | None:
    if len(window) < MIN_PITCHES:
        return None
    recent_mask = window["game_date"].dt.year.isin(RECENT_SEASONS)
    if recent_mask.sum() < MIN_RECENT_PITCHES:
        return None  # not actively pitching

    sort_cols = ["game_date"]
    for c in ("at_bat_number", "pitch_number"):
        if c in window.columns:
            sort_cols.append(c)
    window = window.sort_values(sort_cols).reset_index(drop=True)
    last500 = window.tail(SNAPSHOT_PITCHES)
    n = len(last500)
    fb = last500[last500["pitch_type"].isin(FB_TYPES)]
    br = last500[last500["pitch_type"].isin(BREAKING_TYPES)]
    arm = last500["arm_angle"].dropna() if "arm_angle" in last500 else pd.Series(dtype=float)
    by_game = last500.groupby("game_pk").size()
    arm_med = arm.median() if not arm.empty else np.nan
    anchor_date = last500["game_date"].max()

    out = {
        "anchor": anchor_date,
        "pitches": n,
        "appearances": by_game.size,
        "pitches_per_app": by_game.mean(),
        "fb_velo_mean": fb["release_speed"].mean() if not fb.empty else np.nan,
        "fb_velo_p95": fb["release_speed"].quantile(0.95) if not fb.empty else np.nan,
        "fb_pct": len(fb) / n,
        "breaking_pct": len(br) / n,
        "spin_rate_mean": last500["release_spin_rate"].mean(),
        "extension_mean": last500["release_extension"].mean(),
        "release_pos_z_mean": last500["release_pos_z"].mean(),
        "ivb_mean": last500["pfx_z"].mean() * 12,
        "arm_angle_median": arm_med,
        "is_submarine": float(arm_med < SUBMARINE_THRESHOLD_DEG) if pd.notna(arm_med) else np.nan,
        "arm_angle_missing": float(pd.isna(arm_med)),
    }
    if n >= MIN_PITCHES_FOR_DELTA:
        recent = last500.tail(RECENT_PITCHES)
        baseline = last500.iloc[-SNAPSHOT_PITCHES:-RECENT_PITCHES]
        r = _window_features(recent)
        b = _window_features(baseline)
        out["fb_velo_mean_delta"] = r["fb_velo_mean"] - b["fb_velo_mean"]
        out["fb_velo_p95_delta"] = r["fb_velo_p95"] - b["fb_velo_p95"]
        out["spin_rate_delta"] = r["spin_rate_mean"] - b["spin_rate_mean"]
        out["breaking_pct_delta"] = r["breaking_pct"] - b["breaking_pct"]
        out["pitches_per_app_delta"] = r["pitches_per_app"] - b["pitches_per_app"]
        out["delta_available"] = 1.0
    else:
        for c in ("fb_velo_mean_delta", "fb_velo_p95_delta", "spin_rate_delta",
                  "breaking_pct_delta", "pitches_per_app_delta"):
            out[c] = np.nan
        out["delta_available"] = 0.0
    return out


def tj_history_lookup() -> pd.DataFrame:
    """For each mlbamid in the all-time TJ list, return all surgery dates."""
    full = load_tj()
    full = full[(full["position"] == "P") & (full["mlbamid_int"].notna())].copy()
    full["mlbID"] = full["mlbamid_int"].astype(int)
    full["surgery_date"] = pd.to_datetime(full["surgery_date"])
    grouped = full.groupby("mlbID").agg(
        tj_dates=("surgery_date", list),
        n_tj=("surgery_date", "size"),
        latest_tj=("surgery_date", "max"),
        earliest_tj=("surgery_date", "min"),
        any_level=("level", lambda s: list(s)),
    ).reset_index()
    return grouped


def fit_tj1_model() -> xgb.XGBClassifier:
    df = pd.read_parquet(CACHE / "snapshots_full.parquet")
    df = prepare_tj1(df)
    clf = xgb.XGBClassifier(**{**XGB_PARAMS, "n_estimators": 5})
    clf.fit(df[TJ1_FEATURES].astype(float).values,
            df["target"].astype(int).values, verbose=False)
    return clf


def fit_retear_model() -> xgb.XGBClassifier:
    df = pd.read_parquet(CACHE / "retear_dataset.parquet")
    df = prepare_retear(df)
    clf = xgb.XGBClassifier(**{**XGB_PARAMS, "n_estimators": 10})
    clf.fit(df[RETEAR_FEATURES].astype(float).values,
            df["target"].astype(int).values, verbose=False)
    return clf


def main():
    print("=== STEP 1: collect active pitchers (bref 2025-2026) ===")
    bref = collect_active_pitchers()

    print("\n=== STEP 2: pull TJ history for all active pitchers ===")
    tj_hist = tj_history_lookup()
    active = bref.merge(
        tj_hist[["mlbID", "n_tj", "latest_tj", "earliest_tj"]],
        on="mlbID", how="left",
    )
    active["has_prior_tj"] = active["n_tj"].notna()
    print(f"  active pitchers with prior TJ (any level): "
          f"{active['has_prior_tj'].sum()} / {len(active)}")

    print("\n=== STEP 3: batch-load pitch data ===")
    all_pitches = batch_load_pitches(active["mlbID"].astype(int).tolist())
    print(f"  pitchers with any cache data: {len(all_pitches)}")

    print("\n=== STEP 4: build current P-500 snapshots ===")
    snapshots = []
    for _, r in active.iterrows():
        mid = int(r["mlbID"])
        pitches = all_pitches.get(mid)
        if pitches is None:
            continue
        snap = build_snapshot(pitches, mid)
        if snap is None:
            continue
        snap["player"] = r["Name"]
        snap["mlbamid"] = mid
        snap["age"] = r["Age"]  # bref season age
        snap["age_at_anchor"] = r["Age"] + max(
            0, (snap["anchor"] - pd.Timestamp(f"{r['bref_year']}-06-30")).days / 365.25
        )
        snap["role"] = r["role"]
        snap["is_SP"] = 1.0 if r["role"] == "SP" else 0.0
        snap["has_prior_tj"] = bool(r["has_prior_tj"])
        if r["has_prior_tj"]:
            snap["latest_tj"] = r["latest_tj"]
            snap["earliest_tj"] = r["earliest_tj"]
            snap["months_since_tj1"] = (snap["anchor"] - r["earliest_tj"]).days / 30.4375
            snap["n_prior_tj"] = int(r["n_tj"])
        else:
            snap["latest_tj"] = pd.NaT
            snap["earliest_tj"] = pd.NaT
            snap["months_since_tj1"] = np.nan
            snap["n_prior_tj"] = 0
        snapshots.append(snap)

    df = pd.DataFrame(snapshots)
    print(f"  built {len(df)} snapshots")
    print(f"    with prior TJ: {df['has_prior_tj'].sum()}")
    print(f"    without prior TJ: {(~df['has_prior_tj']).sum()}")

    print("\n=== STEP 5: fit both models ===")
    tj1_clf = fit_tj1_model()
    retear_clf = fit_retear_model()

    print("\n=== STEP 6: score each pitcher with the appropriate model ===")
    # Score with TJ-1 model (pitchers without prior TJ)
    df_tj1 = df[~df["has_prior_tj"]].copy()
    df_tj1 = prepare_tj1(df_tj1.assign(target=0))
    df_tj1["tj1_score"] = tj1_clf.predict_proba(df_tj1[TJ1_FEATURES].astype(float).values)[:, 1]

    # Score with re-tear model (pitchers with prior TJ)
    df_re = df[df["has_prior_tj"]].copy()
    df_re = prepare_retear(df_re.assign(target=0))
    df_re["retear_score"] = retear_clf.predict_proba(df_re[RETEAR_FEATURES].astype(float).values)[:, 1]

    print(f"  TJ-1-model scored:    {len(df_tj1)}  (avg score {df_tj1['tj1_score'].mean():.3f})")
    print(f"  re-tear-model scored: {len(df_re)}   (avg score {df_re['retear_score'].mean():.3f})")

    # Save full scored data
    df_tj1["model_used"] = "TJ-1"
    df_tj1["score"] = df_tj1["tj1_score"]
    df_re["model_used"] = "re-tear"
    df_re["score"] = df_re["retear_score"]
    common = [c for c in df_tj1.columns if c in df_re.columns]
    all_scored = pd.concat([df_tj1[common], df_re[common]], ignore_index=True)
    out_path = CACHE / "active_pitcher_scores.parquet"
    all_scored.to_parquet(out_path, index=False)
    print(f"\nsaved -> {out_path}")

    print("\n" + "="*70)
    print("=== TOP 25 AT-RISK ACTIVE PITCHERS (TJ-1 model, no prior TJ) ===")
    print("="*70)
    top_tj1 = df_tj1.nlargest(25, "tj1_score")[
        ["player", "anchor", "role", "age", "fb_velo_p95",
         "fb_velo_mean_delta", "spin_rate_mean", "spin_rate_delta",
         "breaking_pct", "tj1_score"]
    ]
    print(top_tj1.to_string(index=False))

    print("\n" + "="*70)
    print("=== TOP 25 RE-TEAR RISK (already had >=1 TJ) ===")
    print("="*70)
    top_re = df_re.nlargest(25, "retear_score")[
        ["player", "anchor", "role", "age_at_anchor", "n_prior_tj",
         "months_since_tj1", "fb_velo_p95", "fb_velo_mean_delta",
         "spin_rate_delta", "breaking_pct_delta", "retear_score"]
    ]
    print(top_re.to_string(index=False))

    print("\n=== summary by cohort ===")
    print(f"total active scored: {len(all_scored)}")
    print(f"  TJ-1 model:   {len(df_tj1):4d}  median score {df_tj1['tj1_score'].median():.3f}")
    print(f"  re-tear model: {len(df_re):4d}  median score {df_re['retear_score'].median():.3f}")


if __name__ == "__main__":
    main()
