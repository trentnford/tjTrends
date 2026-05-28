"""Build the re-tear training dataset.

Positives (target=1):  pre-TJ-2 snapshots for pitchers who had a second TJ.
  We already have these for the 2017-2024 cohort -- they're the rows in
  snapshots_full.parquet where tj_number >= 2.

Negatives (target=0): post-TJ-1 snapshots for pitchers with only ONE TJ.
  Built fresh here: for each single-TJ MLB pitcher in the all-time TJ list
  with a valid mlbamid, find their post-TJ-1 pitches in the bulk season
  cache, build a P-500 snapshot anchored at their most recent pitch.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from bulk_pull import available_seasons, load_season
from load_tj import load_tj
from snapshot import (
    MIN_PITCHES_FOR_DELTA,
    RECENT_PITCHES,
    SNAPSHOT_PITCHES,
    _window_features,
)
from features import FB_TYPES, BREAKING_TYPES, SUBMARINE_THRESHOLD_DEG

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)
pd.set_option("display.float_format", "{:.3f}".format)

CACHE = Path(__file__).resolve().parent / "cache"
MIN_PITCHES = 200  # need this many post-TJ-1 pitches to be a viable control
RETEAR_DATASET = CACHE / "retear_dataset.parquet"


def post_tj1_pitches(mlbamid: int, tj1_date: pd.Timestamp) -> pd.DataFrame:
    """Load all pitches in the bulk cache after the pitcher's TJ-1 date.
    NOTE: prefer load_all_pitches_batched() for batch workloads."""
    seasons = sorted(available_seasons())
    if not seasons:
        return pd.DataFrame()
    relevant = [y for y in seasons if y >= tj1_date.year]
    parts = []
    for y in relevant:
        df = load_season(y, pitcher_ids=[int(mlbamid)])
        if df.empty:
            continue
        df["game_date"] = pd.to_datetime(df["game_date"])
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out[out["game_date"] > tj1_date].reset_index(drop=True)


def load_all_pitches_batched(pitcher_ids: list[int]) -> dict[int, pd.DataFrame]:
    """Load each season ONCE filtered to all requested pitcher IDs, then split
    into a dict keyed by mlbamid. Much faster than per-pitcher queries when
    processing many pitchers."""
    seasons = sorted(available_seasons())
    print(f"  batch-loading {len(seasons)} seasons for {len(pitcher_ids)} pitchers...")
    by_pid: dict[int, list[pd.DataFrame]] = {pid: [] for pid in pitcher_ids}
    for y in seasons:
        df = load_season(y, pitcher_ids=pitcher_ids)
        if df.empty:
            continue
        df["game_date"] = pd.to_datetime(df["game_date"])
        for pid, g in df.groupby(df["pitcher"].astype(int)):
            if pid in by_pid:
                by_pid[pid].append(g)
        print(f"    {y}: {len(df):,} pitches matched")
    out = {}
    for pid, parts in by_pid.items():
        if parts:
            out[pid] = pd.concat(parts, ignore_index=True)
    return out


def snapshot_from_window(window: pd.DataFrame) -> dict | None:
    """Compute a P-500 snapshot from a pre-sorted window of post-TJ-1 pitches."""
    if len(window) < MIN_PITCHES:
        return None
    sort_cols = ["game_date"]
    for c in ("at_bat_number", "pitch_number"):
        if c in window.columns:
            sort_cols.append(c)
    window = window.sort_values(sort_cols).reset_index(drop=True)
    last500 = window.tail(SNAPSHOT_PITCHES)
    n = len(last500)
    fb = last500[last500["pitch_type"].isin(FB_TYPES)]
    br = last500[last500["pitch_type"].isin(BREAKING_TYPES)]
    arm_with_data = last500["arm_angle"].dropna() if "arm_angle" in last500 else pd.Series(dtype=float)
    by_game = last500.groupby("game_pk").size()
    arm_med = arm_with_data.median() if not arm_with_data.empty else np.nan
    anchor_date = last500["game_date"].max()

    out = {
        "anchor": anchor_date,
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


def build_negatives() -> pd.DataFrame:
    """For each single-TJ pitcher with a valid mlbamid, build a post-TJ-1 P-500
    snapshot if they have enough MLB pitches in the bulk cache.

    Includes pitchers whose only TJ was at HS/college/minor-league level --- if
    they later pitched in MLB, they are valid re-tear negatives. Excluding them
    would silently miss ~320 currently-active MLB pitchers with prior TJ history.
    """
    full = load_tj()
    single = full[
        (full["position"] == "P")
        & (full["mlbamid_int"].notna())
        & (~full["is_multi_tj"])
    ].copy()
    print(f"single-TJ pitchers (any level) in all-time list: {len(single)}")
    by_level = single["level"].value_counts()
    print(f"  by surgery level: {by_level.to_dict()}")

    # Batch-load ALL pitchers' pitch data in one pass per season (~10 queries
    # instead of ~15,000). Then per-pitcher work is in-memory only.
    pitcher_ids = single["mlbamid_int"].dropna().astype(int).unique().tolist()
    all_pitches = load_all_pitches_batched(pitcher_ids)
    print(f"  loaded pitch data for {len(all_pitches)} pitchers")

    rows = []
    skipped = {"no_pitches": 0, "too_few": 0}
    for _, r in single.iterrows():
        mid = int(r["mlbamid_int"])
        tj1_date = pd.Timestamp(r["surgery_date"])
        pitches = all_pitches.get(mid)
        if pitches is None or pitches.empty:
            skipped["no_pitches"] += 1
            continue
        pitches = pitches[pitches["game_date"] > tj1_date]
        if pitches.empty:
            skipped["no_pitches"] += 1
            continue
        snap = snapshot_from_window(pitches)
        if snap is None:
            skipped["too_few"] += 1
            continue
        snap["player"] = r["player"]
        snap["mlbamid"] = mid
        snap["tj1_date"] = tj1_date
        snap["months_since_tj1"] = (snap["anchor"] - tj1_date).days / 30.4375
        snap["age_at_anchor"] = r["age"] + (snap["anchor"] - tj1_date).days / 365.25
        snap["role"] = "SP" if snap["pitches_per_app"] >= 50 else "RP"
        snap["surgery_level"] = r["level"]
        snap["target"] = 0
        rows.append(snap)

    print(f"built {len(rows)} negatives")
    print(f"  skipped (no post-TJ-1 pitches in cache): {skipped['no_pitches']}")
    print(f"  skipped (< {MIN_PITCHES} post-TJ-1 pitches): {skipped['too_few']}")
    return pd.DataFrame(rows)


def build_positives_from_existing() -> pd.DataFrame:
    """Pull pre-TJ-2 snapshots from snapshots_full.parquet (tj_number >= 2)."""
    snaps = pd.read_parquet(CACHE / "snapshots_full.parquet")
    # We need tj_number from the original TJ list to identify TJ-2 events
    full = load_tj()
    full["mlbamid_int"] = full["mlbamid_int"].astype("Int64")
    full["surgery_date"] = pd.to_datetime(full["surgery_date"])
    snaps["mlbamid"] = snaps["mlbamid"].astype("Int64")
    snaps["anchor"] = pd.to_datetime(snaps["anchor"])
    snaps = snaps.merge(
        full[["mlbamid_int", "surgery_date", "tj_number"]],
        left_on=["mlbamid", "anchor"],
        right_on=["mlbamid_int", "surgery_date"],
        how="left",
    )
    pos = snaps[(snaps["cohort"] == "TJ") & (snaps["tj_number"] >= 2)].copy()
    print(f"positives (pre-TJ-2 snapshots): {len(pos)}")

    # Compute time since TJ-1 (= previous surgery date for these pitchers)
    pos["tj1_date"] = pd.NaT
    for idx, r in pos.iterrows():
        prior = full[
            (full["mlbamid_int"] == r["mlbamid"])
            & (full["surgery_date"] < r["anchor"])
        ].sort_values("surgery_date")
        if not prior.empty:
            pos.at[idx, "tj1_date"] = prior.iloc[-1]["surgery_date"]
    pos["months_since_tj1"] = (
        (pos["anchor"] - pos["tj1_date"]).dt.days / 30.4375
    ).astype(float)
    pos["age_at_anchor"] = pos["age"].astype(float)
    pos["target"] = 1
    return pos[[
        "player", "mlbamid", "anchor", "tj1_date", "months_since_tj1",
        "age_at_anchor", "role", "pitches", "appearances", "pitches_per_app",
        "fb_velo_mean", "fb_velo_p95", "fb_pct", "breaking_pct",
        "spin_rate_mean", "extension_mean", "release_pos_z_mean", "ivb_mean",
        "arm_angle_median", "is_submarine", "arm_angle_missing",
        "fb_velo_mean_delta", "fb_velo_p95_delta", "spin_rate_delta",
        "breaking_pct_delta", "pitches_per_app_delta", "delta_available",
        "target",
    ]]


def main():
    print("=== building POSITIVES (pre-TJ-2 snapshots) ===")
    pos = build_positives_from_existing()
    print(f"\n  months_since_tj1 distribution: min={pos['months_since_tj1'].min():.1f}, "
          f"median={pos['months_since_tj1'].median():.1f}, "
          f"max={pos['months_since_tj1'].max():.1f}")
    print(f"  age_at_anchor distribution: min={pos['age_at_anchor'].min():.0f}, "
          f"median={pos['age_at_anchor'].median():.0f}, "
          f"max={pos['age_at_anchor'].max():.0f}")

    print("\n=== building NEGATIVES (post-TJ-1, no re-tear) ===")
    neg = build_negatives()
    print(f"\n  months_since_tj1 distribution: min={neg['months_since_tj1'].min():.1f}, "
          f"median={neg['months_since_tj1'].median():.1f}, "
          f"max={neg['months_since_tj1'].max():.1f}")
    print(f"  age_at_anchor distribution: min={neg['age_at_anchor'].min():.0f}, "
          f"median={neg['age_at_anchor'].median():.0f}, "
          f"max={neg['age_at_anchor'].max():.0f}")

    # Align columns
    common = sorted(set(pos.columns) & set(neg.columns))
    combined = pd.concat([pos[common], neg[common]], ignore_index=True)
    combined.to_parquet(RETEAR_DATASET, index=False)
    print(f"\n=== combined: {len(combined)} rows ({pos.shape[0]} positives, "
          f"{neg.shape[0]} negatives) ===")
    print(f"saved -> {RETEAR_DATASET}")
    print(f"\nby role: {combined['role'].value_counts().to_dict()}")
    print(f"\npositive-rate: {(combined['target']==1).mean():.1%}")


if __name__ == "__main__":
    main()
