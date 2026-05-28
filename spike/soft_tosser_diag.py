"""Diagnose what distinguishes soft-tosser TJs from soft-tosser controls.

The XGBoost model misses soft-tossing TJ pitchers (Steven Wright, Brent Suter,
John Lamb, etc.) because velo-based features can't see their injury pathway.
What features WOULD have distinguished them from non-TJ soft-tossers?
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from model import prepare

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", "{:.3f}".format)

CACHE = Path(__file__).resolve().parent / "cache"

SOFT_TOSSER_THRESHOLD = 95.0  # fb_velo_p95 below this is "soft-tosser"


def main():
    use_full = os.environ.get("TJ_FULL_COHORT") == "1"
    fp = CACHE / ("snapshots_full.parquet" if use_full else "snapshots_spike.parquet")
    df = pd.read_parquet(fp)
    df = prepare(df)
    df["velo_band"] = np.where(df["fb_velo_p95"] < SOFT_TOSSER_THRESHOLD,
                                "soft (p95<95)", "velo (p95>=95)")

    print(f"dataset: {len(df)} rows")
    print(f"\n=== velo-band cohort breakdown ===")
    print(df.groupby(["velo_band", "cohort"]).size().unstack(fill_value=0).to_string())

    print(f"\n=== TJ rate by velo band ===")
    rates = df.groupby("velo_band").agg(
        n=("target", "size"),
        n_tj=("target", "sum"),
    )
    rates["tj_rate"] = rates["n_tj"] / rates["n"]
    print(rates.to_string())

    print(f"\n=== feature comparison: soft-tosser TJ vs soft-tosser control ===")
    soft = df[df["velo_band"] == "soft (p95<95)"].copy()
    soft["group"] = soft["cohort"]
    metrics = [
        "fb_velo_p95", "fb_velo_mean", "spin_rate_mean", "breaking_pct",
        "extension_mean", "ivb_mean", "arm_angle_median", "pitches_per_app",
        "fb_velo_mean_delta", "spin_rate_delta", "breaking_pct_delta",
        "age", "is_SP", "is_submarine",
    ]
    desc = soft.groupby("group")[metrics].agg(["mean", "std"]).T
    print(desc.to_string())

    print("\n=== differences (TJ minus control) within soft band ===")
    tj_soft = soft[soft["cohort"] == "TJ"][metrics].mean()
    ctrl_soft = soft[soft["cohort"] == "control"][metrics].mean()
    diff = pd.DataFrame({
        "TJ_mean": tj_soft,
        "ctrl_mean": ctrl_soft,
        "TJ_minus_ctrl": tj_soft - ctrl_soft,
        "TJ_n": (soft["cohort"]=="TJ").sum(),
        "ctrl_n": (soft["cohort"]=="control").sum(),
    })
    print(diff.to_string())

    print("\n=== same comparison within velo-pathway band (for contrast) ===")
    velo = df[df["velo_band"] == "velo (p95>=95)"]
    tj_v = velo[velo["cohort"] == "TJ"][metrics].mean()
    ctrl_v = velo[velo["cohort"] == "control"][metrics].mean()
    diff_v = pd.DataFrame({
        "TJ_mean": tj_v,
        "ctrl_mean": ctrl_v,
        "TJ_minus_ctrl": tj_v - ctrl_v,
    })
    print(diff_v.to_string())

    print("\n=== individual soft-tosser TJs (the ones xgb misses) ===")
    soft_tj = soft[soft["cohort"] == "TJ"].sort_values("fb_velo_p95")
    print(soft_tj[["player","anchor","role","age","fb_velo_p95","fb_velo_mean",
                   "spin_rate_mean","breaking_pct","arm_angle_median",
                   "fb_velo_mean_delta","is_multi_tj"]].to_string(index=False))


if __name__ == "__main__":
    main()
