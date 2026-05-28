"""Tier-matched control sampler.

For each TJ pitcher, find K non-TJ MLB pitchers matched on:
  - same season
  - age within +/- AGE_TOL
  - same role (SP if GS/G >= ROLE_THRESH, else RP)
  - IP within +/- IP_TOL_PCT of TJ pitcher's IP

NOT matched on velo / spin / breaking-ball usage --- those are comparison targets,
matching on them would bias away the signal.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from load_tj import load_tj

BREF_CACHE = Path(__file__).resolve().parent / "cache" / "bref"
BREF_CACHE.mkdir(parents=True, exist_ok=True)

AGE_TOL = 2
ROLE_THRESH = 0.5
IP_TOL_PCT = 0.40
K_PER_TJ = 3
MIN_IP_FLOOR = 5.0  # exclude pitchers with trivially small workloads


def bref_for_season(year: int) -> pd.DataFrame:
    fp = BREF_CACHE / f"bref_{year}.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    import pybaseball as pb
    print(f"  pulling bref {year}")
    df = pb.pitching_stats_bref(year)
    df = df[df["Lev"].str.startswith("Maj", na=False)].copy()
    df["year"] = year
    df["mlbID"] = pd.to_numeric(df["mlbID"], errors="coerce").astype("Int64")
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["G"] = pd.to_numeric(df["G"], errors="coerce")
    df["GS"] = pd.to_numeric(df["GS"], errors="coerce")
    df["IP"] = pd.to_numeric(df["IP"], errors="coerce")
    df["gs_pct"] = df["GS"] / df["G"].replace(0, np.nan)
    df["role"] = np.where(df["gs_pct"] >= ROLE_THRESH, "SP", "RP")
    df = df.dropna(subset=["mlbID", "Age", "IP"]).reset_index(drop=True)
    df.to_parquet(fp)
    return df


def load_all_bref(years: range) -> pd.DataFrame:
    return pd.concat([bref_for_season(y) for y in years], ignore_index=True)


def match_for_tj(tj_row: pd.Series, bref: pd.DataFrame,
                 all_tj_ids: set[int], k: int = K_PER_TJ,
                 rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Return k matched controls for one TJ pitcher (may return fewer if pool is thin)."""
    if rng is None:
        rng = np.random.default_rng(0)
    year = tj_row["surgery_date"].year
    tj_id = int(tj_row["mlbamid_int"])
    tj_age = tj_row["age"]
    tj_bref = bref[(bref["year"] == year) & (bref["mlbID"] == tj_id)]
    if tj_bref.empty:
        # try year before (if surgery early-season)
        tj_bref = bref[(bref["year"] == year - 1) & (bref["mlbID"] == tj_id)]
        if tj_bref.empty:
            return pd.DataFrame()
        year = year - 1
    tj_bref = tj_bref.iloc[0]
    tj_ip = tj_bref["IP"]
    tj_role = tj_bref["role"]
    if tj_ip < MIN_IP_FLOOR:
        return pd.DataFrame()

    pool = bref[
        (bref["year"] == year)
        & (bref["mlbID"] != tj_id)
        & (~bref["mlbID"].isin(all_tj_ids))
        & ((bref["Age"] - tj_age).abs() <= AGE_TOL)
        & (bref["role"] == tj_role)
        & (bref["IP"] >= max(MIN_IP_FLOOR, tj_ip * (1 - IP_TOL_PCT)))
        & (bref["IP"] <= tj_ip * (1 + IP_TOL_PCT))
    ]

    if pool.empty:
        return pd.DataFrame()

    take = min(k, len(pool))
    picks = pool.sample(n=take, random_state=int(rng.integers(0, 10**9)))
    picks = picks[["mlbID", "Name", "Age", "IP", "G", "GS", "role", "year"]].copy()
    picks["match_for_tj_id"] = tj_id
    picks["match_for_tj_player"] = tj_row["player"]
    picks["match_for_tj_surgery"] = tj_row["surgery_date"]
    picks["match_anchor"] = pd.Timestamp(f"{year}-09-30")
    return picks


def build_matched_controls(tj_sample: pd.DataFrame) -> pd.DataFrame:
    full_tj = load_tj()
    all_tj_ids = set(full_tj["mlbamid_int"].dropna().astype(int).tolist())

    years = range(int(tj_sample["surgery_date"].dt.year.min()) - 1,
                  int(tj_sample["surgery_date"].dt.year.max()) + 1)
    bref = load_all_bref(years)
    print(f"bref pool: {len(bref)} pitcher-seasons across {len(list(years))} years")

    rng = np.random.default_rng(7)
    parts = []
    misses = []
    for _, r in tj_sample.iterrows():
        m = match_for_tj(r, bref, all_tj_ids, rng=rng)
        if m.empty:
            misses.append(r["player"])
        else:
            parts.append(m)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    print(f"matched: {tj_sample['player'].nunique() - len(misses)} / {tj_sample['player'].nunique()} TJ pitchers")
    if misses:
        print(f"unmatched: {misses}")
    return out


if __name__ == "__main__":
    from sample import pick_sample
    s = pick_sample()
    controls = build_matched_controls(s)
    print()
    print(f"total controls: {len(controls)}, unique pitchers: {controls['mlbID'].nunique()}")
    print()
    print("first 20 matches:")
    print(controls.head(20).to_string(index=False))

    # save
    out_path = Path(__file__).parent / "cache" / "matched_controls.parquet"
    controls.to_parquet(out_path)
    print(f"\nsaved -> {out_path}")
