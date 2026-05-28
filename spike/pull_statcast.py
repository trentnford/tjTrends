"""Pull and cache Statcast pitch-level data for a list of pitchers."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd
from pybaseball import statcast_pitcher

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

WINDOW_MONTHS = 24


def cache_path(mlbamid: int, anchor: pd.Timestamp) -> Path:
    return CACHE_DIR / f"{mlbamid}_{anchor.date().isoformat()}.parquet"


def pull_one(mlbamid: int, anchor: pd.Timestamp, months: int = WINDOW_MONTHS) -> pd.DataFrame:
    fp = cache_path(mlbamid, anchor)
    if fp.exists():
        return pd.read_parquet(fp)

    start = (anchor - pd.DateOffset(months=months)).date().isoformat()
    end = anchor.date().isoformat()
    print(f"  pulling {mlbamid}  {start} -> {end}")
    try:
        df = statcast_pitcher(start, end, mlbamid)
    except Exception as e:
        print(f"  ERROR {mlbamid}: {e}")
        return pd.DataFrame()

    if df is None or df.empty:
        df = pd.DataFrame()
    df.to_parquet(fp)
    return df


def pull_many(sample: pd.DataFrame) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    for _, row in sample.iterrows():
        mlbamid = int(row["mlbamid_int"])
        anchor = pd.Timestamp(row["surgery_date"])
        print(f"{row['player']}  (mlbamid={mlbamid}, surgery={anchor.date()})")
        df = pull_one(mlbamid, anchor)
        out[mlbamid] = df
        print(f"  -> {len(df)} pitches")
    return out


if __name__ == "__main__":
    from sample import pick_sample

    s = pick_sample()
    data = pull_many(s)

    print("\n=== summary ===")
    rows = []
    for _, r in s.iterrows():
        df = data.get(int(r["mlbamid_int"]), pd.DataFrame())
        rows.append({
            "player": r["player"],
            "surgery": r["surgery_date"].date(),
            "pitches_pulled": len(df),
            "cols": len(df.columns) if len(df) else 0,
        })
    print(pd.DataFrame(rows).to_string(index=False))
