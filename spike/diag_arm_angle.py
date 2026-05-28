"""Diagnose the arm angle TJ-vs-control gap.

Hypothesis to test: the gap is real, not a code/era artifact. Specifically:
  1. arm_angle is Statcast-tracked only from 2020+. Pre-2020 anchors silently
     drop out of the mean. Confirm both cohorts have the same era exposure.
  2. Per-pitcher arm angles --- is the gap pulled by a few outliers, or
     is it broadly distributed?
  3. Re-compute the gap restricting both cohorts to 2020+ anchors only.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_all
from report2 import attach_tj_bref, build_control_sample_df
from sample import pick_sample

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", "{:.2f}".format)

CACHE = Path(__file__).resolve().parent / "cache"


def main():
    tj_sample = attach_tj_bref(pick_sample())
    matched = pd.read_parquet(CACHE / "matched_controls.parquet")
    ctrl_sample = build_control_sample_df(matched)

    tj_traj = build_all(tj_sample).assign(cohort="TJ")
    ctrl_traj = build_all(ctrl_sample).assign(cohort="control")
    tj_traj["role"] = tj_traj["player"].map(dict(zip(tj_sample.player, tj_sample.role)))
    ctrl_traj["role"] = ctrl_traj["player"].map(dict(zip(ctrl_sample.player, ctrl_sample.role)))
    traj = pd.concat([tj_traj, ctrl_traj], ignore_index=True).dropna(subset=["role"])
    traj["anchor_year"] = pd.to_datetime(traj["surgery_date"]).dt.year

    print("=== arm_angle data coverage ===")
    # How many pitcher-buckets have non-null arm_angle vs total
    cov = traj.assign(has_arm=traj["arm_angle_mean"].notna()).groupby(
        ["cohort", "role"]
    ).agg(
        rows=("has_arm", "size"),
        with_arm=("has_arm", "sum"),
    ).reset_index()
    cov["pct"] = (cov["with_arm"] / cov["rows"]).round(2)
    print(cov.to_string(index=False))

    print("\n=== arm_angle availability by anchor year ===")
    by_year = traj.assign(has_arm=traj["arm_angle_mean"].notna()).groupby(
        ["anchor_year", "cohort"]
    )["has_arm"].agg(["size", "sum"]).reset_index()
    by_year["pct"] = (by_year["sum"] / by_year["size"]).round(2)
    print(by_year.to_string(index=False))

    print("\n=== per-pitcher P-500 arm angle (within-pitcher avg) ===")
    p500 = traj[(traj["bucket"] == "P-500") & traj["arm_angle_mean"].notna()].copy()
    print("\nTJ-RP pitchers contributing:")
    print(p500[(p500["cohort"]=="TJ") & (p500["role"]=="RP")][
        ["player","anchor_year","arm_angle_mean","arm_angle_coverage","pitches"]
    ].sort_values("arm_angle_mean").to_string(index=False))
    print("\nControl-RP pitchers contributing (first 20 by name):")
    print(p500[(p500["cohort"]=="control") & (p500["role"]=="RP")][
        ["player","anchor_year","arm_angle_mean","arm_angle_coverage","pitches"]
    ].sort_values("arm_angle_mean").head(20).to_string(index=False))

    print("\n=== distribution summary (P-500, has arm_angle) ===")
    summary = p500.groupby(["cohort","role"])["arm_angle_mean"].describe()
    print(summary.to_string())

    print("\n=== gap restricted to 2020+ anchors only (apples-to-apples era) ===")
    era = traj[traj["anchor_year"] >= 2020]
    era_agg = era.groupby(["cohort","role","bucket"], observed=True).agg(
        n=("player","nunique"),
        arm_angle=("arm_angle_mean","mean"),
        arm_coverage=("arm_angle_coverage","mean"),
    ).reset_index()
    print(era_agg.to_string(index=False))


if __name__ == "__main__":
    main()
