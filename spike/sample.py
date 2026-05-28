"""Pick a small, diverse spike sample of MLB TJ pitchers."""
from __future__ import annotations

import pandas as pd

from load_tj import load_tj


def pick_full_cohort() -> pd.DataFrame:
    """All MLB pitcher TJ events 2017-2024 with valid mlbamid."""
    df = load_tj()
    mlb_p = df[
        (df["level"] == "MLB")
        & (df["position"] == "P")
        & (df["mlbamid_int"].notna())
        & (df["surgery_date"].dt.year.between(2017, 2024))
    ].copy()
    return mlb_p[
        ["player", "mlbamid_int", "surgery_date", "throws", "age",
         "tj_number", "tj_count", "is_multi_tj"]
    ].sort_values("surgery_date").reset_index(drop=True)


def pick_sample(n_single: int = 58, n_multi: int = 17) -> pd.DataFrame:
    df = load_tj()
    mlb_p = df[
        (df["level"] == "MLB")
        & (df["position"] == "P")
        & (df["mlbamid_int"].notna())
        & (df["surgery_date"].dt.year.between(2017, 2024))
    ].copy()

    rng = 42
    multi = (
        mlb_p[mlb_p["is_multi_tj"]]
        .sort_values("surgery_date")
        .groupby("player")
        .head(1)
        .sample(n=min(n_multi, mlb_p["is_multi_tj"].sum()), random_state=rng)
    )

    single_pool = mlb_p[~mlb_p["is_multi_tj"]]
    single = single_pool.sample(n=n_single, random_state=rng)

    sample = pd.concat([multi, single], ignore_index=True)
    return sample[
        ["player", "mlbamid_int", "surgery_date", "throws", "age",
         "tj_number", "tj_count", "is_multi_tj"]
    ].sort_values("surgery_date").reset_index(drop=True)


if __name__ == "__main__":
    s = pick_sample()
    print(s.to_string(index=False))
    print(f"\nTotal: {len(s)} | multi-TJ rows: {s['is_multi_tj'].sum()}")
    print(f"Year range: {s['surgery_date'].dt.year.min()} - {s['surgery_date'].dt.year.max()}")
