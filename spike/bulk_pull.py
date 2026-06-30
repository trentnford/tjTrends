"""Bulk Statcast pulls by season --- the right pattern for repeated analysis.

Tradeoff vs per-pitcher pull:
    Per-pitcher (pull_statcast.pull_one):
        - One HTTP request per pitcher, ~5-15 sec each (server query time).
        - Right for one-off small samples (< ~50 pitchers).
        - Must re-pull when sample changes.
    Per-season (this module):
        - One HTTP request per ~7-day chunk; pybaseball parallelizes them.
        - One season ~700k pitches, ~3-5 min to pull, ~300-500 MB parquet.
        - Once cached, EVERY downstream analysis is local --- zero network.
        - Adding/changing pitcher samples is free.
        - Right for any analysis that will iterate, or that needs > ~50 pitchers.

For the TJ project this is the production data layer.  All feature pipelines
should read from the local season parquets, not from Savant.

Usage:
    from bulk_pull import ensure_seasons, load_pitcher_window
    ensure_seasons(range(2017, 2025))         # one-time pull
    df = load_pitcher_window(669456, '2022-04-12', '2024-04-12')
"""
from __future__ import annotations

import warnings
from datetime import date
from pathlib import Path
from typing import Iterable

import pandas as pd

warnings.filterwarnings("ignore")

SEASON_DIR = Path(__file__).resolve().parent / "cache" / "seasons"
SEASON_DIR.mkdir(parents=True, exist_ok=True)

# Inclusive bounds for "a season" --- spring training through World Series.
# Savant has tracking data for spring training and playoffs, but we keep to
# regular-season + playoff dates.
SEASON_START_MD = (3, 15)
SEASON_END_MD = (11, 15)


def season_path(year: int) -> Path:
    return SEASON_DIR / f"season_{year}.parquet"


def season_bounds(year: int) -> tuple[str, str]:
    s = date(year, *SEASON_START_MD)
    e = date(year, *SEASON_END_MD)
    today = date.today()
    if e > today:
        e = today  # don't request future dates
    return s.isoformat(), e.isoformat()


def pull_season(year: int, force: bool = False) -> Path:
    """Pull one season's worth of Statcast pitch data, cache as parquet."""
    fp = season_path(year)
    if fp.exists() and not force:
        return fp

    from pybaseball import statcast
    start, end = season_bounds(year)
    print(f"pulling season {year}  ({start} -> {end})")
    df = statcast(start, end, parallel=True, verbose=True)
    if df is None or df.empty:
        print(f"  no data for {year}")
        return fp
    # Statcast returns 'pitcher' as the MLBAM ID column for the pitcher.
    df["pitcher"] = pd.to_numeric(df["pitcher"], errors="coerce").astype("Int64")
    df["game_date"] = pd.to_datetime(df["game_date"])
    df.to_parquet(fp, index=False)
    size_mb = fp.stat().st_size / (1024 * 1024)
    print(f"  -> {len(df):,} pitches, {size_mb:.0f} MB")
    return fp


def ensure_seasons(years: Iterable[int], force: bool = False) -> list[Path]:
    return [pull_season(y, force=force) for y in years]


def available_seasons() -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in SEASON_DIR.glob("season_*.parquet"))


def load_season(year: int, columns: list[str] | None = None,
                pitcher_ids: list[int] | None = None) -> pd.DataFrame:
    """Read one season's parquet, optionally filtered by pitcher IDs (pushdown)."""
    fp = season_path(year)
    if not fp.exists():
        raise FileNotFoundError(
            f"season {year} not cached --- call ensure_seasons([{year}]) first"
        )
    filters = None
    if pitcher_ids:
        filters = [("pitcher", "in", list(pitcher_ids))]
    return pd.read_parquet(fp, columns=columns, filters=filters)


def load_pitcher_window(
    mlbamid: int,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Drop-in for per-pitcher pulls --- but reads from local season cache."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    years = list(range(start_ts.year, end_ts.year + 1))

    parts = []
    for y in years:
        if not season_path(y).exists():
            raise FileNotFoundError(
                f"season {y} not cached --- needed for window "
                f"{start_ts.date()} to {end_ts.date()}"
            )
        df = load_season(y, columns=columns, pitcher_ids=[int(mlbamid)])
        if not df.empty:
            parts.append(df)

    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    mask = (out["game_date"] >= start_ts) & (out["game_date"] <= end_ts)
    return out[mask].reset_index(drop=True)


def load_pitcher_seasons(mlbamid: int, years: Iterable[int]) -> pd.DataFrame:
    """Pull all of one pitcher's pitches across given seasons (no date filter)."""
    parts = []
    for y in years:
        try:
            parts.append(load_season(y, pitcher_ids=[int(mlbamid)]))
        except FileNotFoundError:
            continue
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "pull":
        args = sys.argv[2:]
        force = "--force" in args
        years = [int(y) for y in args if y != "--force"]
        years = years if years else range(2017, 2025)
        ensure_seasons(years, force=force)
    else:
        avail = available_seasons()
        print(f"cached seasons: {avail}")
        for y in avail:
            fp = season_path(y)
            n = len(pd.read_parquet(fp, columns=["pitcher"]))
            print(f"  {y}: {n:,} pitches, {fp.stat().st_size / 1024 / 1024:.0f} MB")
        print()
        print("Usage:")
        print("  python3 bulk_pull.py pull                  # all seasons 2017-2024")
        print("  python3 bulk_pull.py pull 2023 2024        # specific seasons")
        print("  python3 bulk_pull.py pull 2026 --force     # re-pull even if cached")
