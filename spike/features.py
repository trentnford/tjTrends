"""Compute v1 feature trajectories per pitcher, bucketed by PITCH COUNT before anchor.

Pitch-count buckets self-normalize for workload and eliminate the offseason-gap
artifact that calendar-month buckets had.

Buckets are ROLE-SPECIFIC because SPs and RPs are on very different volume scales:
  SP: 200 / 500 / 1500 / 3000 / 5000  (P-200 ~= 2 starts, P-500 ~= 5 starts)
  RP: 100 / 300 /  700 / 1500 / 3000  (P-100 ~= 7 outings, P-300 ~= 3 weeks)

Arm angle is reported as MEDIAN (not mean) because the population has bimodal
distribution: a tail of submariners/sidearmers (< 25 deg) pulls means around.
A separate `submarine_pitch_pct` feature flags how much of the bucket was
sub/sidearm motion --- this is more useful for modeling than the raw angle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent / "cache"

FB_TYPES = {"FF", "SI", "FT", "FC"}
BREAKING_TYPES = {"SL", "CU", "KC", "SV", "ST", "SC"}

# Role-specific bucket schemes
BUCKET_EDGES_BY_ROLE = {
    "SP": [0, 200, 500, 1500, 3000, 5000],
    "RP": [0, 100, 300, 700, 1500, 3000],
}
BUCKET_LABELS_BY_ROLE = {
    "SP": ["P-200", "P-500", "P-1500", "P-3000", "P-5000"],
    "RP": ["P-100", "P-300", "P-700", "P-1500", "P-3000"],
}
# Union for ordering across both roles
ALL_BUCKET_LABELS = ["P-100", "P-200", "P-300", "P-500", "P-700",
                     "P-1500", "P-3000", "P-5000"]

MIN_PITCHES_PER_BUCKET = 30  # min for a bucket to be considered reportable
SUBMARINE_THRESHOLD_DEG = 25.0  # arm angles below this are sub/sidearm


def add_pitch_bucket(df: pd.DataFrame, anchor: pd.Timestamp, role: str) -> pd.DataFrame:
    """Assign each pitch to a reverse-rank bucket using the role's edge scheme."""
    if role not in BUCKET_EDGES_BY_ROLE:
        raise ValueError(f"unknown role: {role!r}")
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df[df["game_date"] <= anchor.normalize()]
    if df.empty:
        return df

    sort_cols = ["game_date"]
    for c in ("at_bat_number", "pitch_number"):
        if c in df.columns:
            sort_cols.append(c)
    df = df.sort_values(sort_cols).reset_index(drop=True)
    df["reverse_rank"] = np.arange(len(df), 0, -1)

    df["bucket"] = pd.cut(
        df["reverse_rank"],
        bins=BUCKET_EDGES_BY_ROLE[role],
        labels=BUCKET_LABELS_BY_ROLE[role],
        right=True,
    )
    return df.dropna(subset=["bucket"])


def per_bucket_features(group: pd.DataFrame) -> pd.Series:
    by_game = group.groupby("game_pk").size()
    rest_days = (
        group[["game_pk", "game_date"]]
        .drop_duplicates()
        .sort_values("game_date")["game_date"]
        .diff()
        .dt.days
    )
    fb = group[group["pitch_type"].isin(FB_TYPES)]
    br = group[group["pitch_type"].isin(BREAKING_TYPES)]
    n = len(group)
    arm_with_data = (
        group["arm_angle"].dropna() if "arm_angle" in group else pd.Series(dtype=float)
    )
    submarine_pct = (
        (arm_with_data < SUBMARINE_THRESHOLD_DEG).mean() if not arm_with_data.empty else np.nan
    )
    return pd.Series({
        "appearances": by_game.size,
        "pitches": n,
        "pitches_per_app": by_game.mean(),
        "median_days_rest": rest_days.median(),
        "fb_velo_mean": fb["release_speed"].mean(),
        "fb_velo_p95": fb["release_speed"].quantile(0.95),
        "fb_pct": len(fb) / n if n else np.nan,
        "breaking_pct": len(br) / n if n else np.nan,
        "spin_rate_mean": group["release_spin_rate"].mean(),
        "extension_mean": group["release_extension"].mean(),
        "release_pos_x_mean": group["release_pos_x"].mean(),
        "release_pos_z_mean": group["release_pos_z"].mean(),
        "ivb_mean": group["pfx_z"].mean() * 12,
        "arm_angle_median": arm_with_data.median() if not arm_with_data.empty else np.nan,
        "arm_angle_coverage": arm_with_data.shape[0] / n if n else 0.0,
        "submarine_pct": submarine_pct,
    })


WINDOW_MONTHS = 24


def _load_pitch_data(mlbamid: int, anchor: pd.Timestamp) -> pd.DataFrame:
    """Try bulk season cache first, fall back to per-pitcher parquet."""
    start = (anchor - pd.DateOffset(months=WINDOW_MONTHS))
    try:
        from bulk_pull import load_pitcher_window, season_path
        # Only use bulk if all required seasons are present
        needed = range(start.year, anchor.year + 1)
        if all(season_path(y).exists() for y in needed):
            return load_pitcher_window(mlbamid, start, anchor)
    except Exception:
        pass
    fp = CACHE_DIR / f"{mlbamid}_{anchor.date().isoformat()}.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    return pd.DataFrame()


def trajectory(mlbamid: int, anchor: pd.Timestamp, player: str, role: str) -> pd.DataFrame:
    df = _load_pitch_data(mlbamid, anchor)
    if df.empty:
        return pd.DataFrame()
    df = add_pitch_bucket(df, anchor, role)
    if df.empty:
        return pd.DataFrame()
    feats = df.groupby("bucket", observed=True).apply(
        per_bucket_features, include_groups=False
    )
    feats = feats[feats["pitches"] >= MIN_PITCHES_PER_BUCKET]
    feats["player"] = player
    feats["mlbamid"] = mlbamid
    feats["surgery_date"] = anchor
    feats["role"] = role
    return feats.reset_index()


def build_all(sample: pd.DataFrame) -> pd.DataFrame:
    """sample must have a `role` column (SP or RP)."""
    if "role" not in sample.columns:
        raise ValueError("sample must include a `role` column")
    parts = []
    for _, r in sample.iterrows():
        role = r["role"]
        if role not in BUCKET_EDGES_BY_ROLE:
            continue
        t = trajectory(int(r["mlbamid_int"]), pd.Timestamp(r["surgery_date"]),
                       r["player"], role)
        if not t.empty:
            t["is_multi_tj"] = r.get("is_multi_tj", False)
            parts.append(t)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


if __name__ == "__main__":
    from sample import pick_sample
    from report2 import attach_tj_bref
    s = attach_tj_bref(pick_sample())
    feats = build_all(s)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:.2f}".format)

    print("=== Bieber (SP) ===")
    print(feats[feats["player"] == "Shane Bieber"][
        ["bucket", "pitches", "pitches_per_app", "fb_velo_mean", "fb_velo_p95",
         "breaking_pct", "spin_rate_mean", "arm_angle_median", "submarine_pct"]
    ].to_string(index=False))

    print("\n=== Felix Bautista (RP) ===")
    print(feats[feats["player"] == "Felix Bautista"][
        ["bucket", "pitches", "pitches_per_app", "fb_velo_mean", "fb_velo_p95",
         "breaking_pct", "spin_rate_mean", "arm_angle_median", "submarine_pct"]
    ].to_string(index=False))

    print("\n=== bucket coverage by role ===")
    for role in ("SP", "RP"):
        sub = feats[feats["role"] == role]
        print(f"\n{role}:")
        cov = sub.groupby("bucket", observed=True)["player"].nunique()
        print(cov.reindex(BUCKET_LABELS_BY_ROLE[role]).fillna(0).astype(int).to_string())
