"""Load and clean the TJ surgeries CSV."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).resolve().parent.parent / "tjNamesList.csv"

COLUMNS = [
    "player", "surgery_date", "team", "level", "position", "throws",
    "country", "high_school", "college", "age",
    "return_date", "recovery_months", "mlbamid", "fgid", "surgeon",
    "post_tj_mlb_g", "post_tj_mlb_ip_pa", "active",
    "year", "month", "day",
    "started_throwing", "mound", "bullpen", "live_hitters", "game",
    "setback1", "setback1_type", "setback2", "setback2_type",
    "pre_g", "pre_gs", "pre_ip", "pre_kbb_pct", "pre_era_minus", "pre_fip_minus",
    "post_g", "post_gs", "post_ip", "post_kbb_pct", "post_era_minus", "post_fip_minus",
]


def load_tj(path: Path = CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        skiprows=4,
        header=None,
        names=COLUMNS,
        dtype={"mlbamid": "string", "fgid": "string"},
    )

    df["surgery_date"] = pd.to_datetime(df["surgery_date"], format="%m/%d/%Y", errors="coerce")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["mlbamid_int"] = pd.to_numeric(df["mlbamid"], errors="coerce").astype("Int64")

    df = df.dropna(subset=["player", "surgery_date"]).reset_index(drop=True)

    counts = df.groupby("player", dropna=False)["surgery_date"].transform("count")
    df["tj_count"] = counts.astype("Int64")
    df["is_multi_tj"] = df["tj_count"] > 1
    df["tj_number"] = df.sort_values("surgery_date").groupby("player").cumcount() + 1

    return df


if __name__ == "__main__":
    df = load_tj()
    print(f"Rows: {len(df)}")
    print(f"Unique pitchers: {df['player'].nunique()}")
    print(f"Pitchers with multiple TJs: {df[df['is_multi_tj']]['player'].nunique()}")
    print("\nBy level:")
    print(df["level"].value_counts().head(10))
    print("\nBy year (last 15):")
    print(df["surgery_date"].dt.year.value_counts().sort_index().tail(15))
    print("\nMLB pitchers (P only):")
    mlb_p = df[(df["level"] == "MLB") & (df["position"] == "P")]
    print(f"  count: {len(mlb_p)}")
    print(f"  with mlbamid: {mlb_p['mlbamid_int'].notna().sum()}")
    print(f"  2016+: {(mlb_p['surgery_date'].dt.year >= 2016).sum()}")
