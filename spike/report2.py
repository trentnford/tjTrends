"""Updated report: scaled TJ + tier-matched controls + role-specific pitch buckets."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import os

from features import (
    ALL_BUCKET_LABELS,
    BUCKET_LABELS_BY_ROLE,
    build_all,
)
from match_controls import bref_for_season
from sample import pick_full_cohort, pick_sample


def _pick():
    if os.environ.get("TJ_FULL_COHORT") == "1":
        return pick_full_cohort()
    return pick_sample()


def _matched_path():
    if os.environ.get("TJ_FULL_COHORT") == "1":
        return CACHE / "matched_controls_full.parquet"
    return CACHE / "matched_controls.parquet"

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)
pd.set_option("display.float_format", "{:.2f}".format)

CACHE = Path(__file__).resolve().parent / "cache"


def attach_tj_bref(tj_sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in tj_sample.iterrows():
        mid = int(r["mlbamid_int"])
        year = r["surgery_date"].year
        record = None
        for try_year in (year, year - 1):
            br = bref_for_season(try_year)
            hit = br[br["mlbID"] == mid]
            if not hit.empty:
                record = hit.iloc[0]
                break
        if record is not None:
            rows.append({
                "player": r["player"], "mlbamid_int": mid,
                "surgery_date": r["surgery_date"],
                "throws": r["throws"], "age": r["age"],
                "tj_count": r["tj_count"], "is_multi_tj": r["is_multi_tj"],
                "ip": record["IP"], "g": record["G"], "gs": record["GS"],
                "role": record["role"],
            })
    return pd.DataFrame(rows)


def build_control_sample_df(matched: pd.DataFrame) -> pd.DataFrame:
    keep = ["mlbID", "Name", "match_anchor", "role", "IP", "Age"]
    u = matched[keep].drop_duplicates(subset=["mlbID", "match_anchor"]).copy()
    return pd.DataFrame({
        "player": u["Name"],
        "mlbamid_int": u["mlbID"].astype(int),
        "surgery_date": u["match_anchor"],
        "throws": "R",
        "age": u["Age"],
        "tj_count": 0, "tj_number": 0, "is_multi_tj": False,
        "ip": u["IP"], "role": u["role"],
    }).reset_index(drop=True)


AGG_SPEC = dict(
    n=("player", "nunique"),
    fb_velo=("fb_velo_mean", "mean"),
    fb_velo_p95=("fb_velo_p95", "mean"),
    breaking_pct=("breaking_pct", "mean"),
    pit_per_app=("pitches_per_app", "mean"),
    spin=("spin_rate_mean", "mean"),
    extension=("extension_mean", "mean"),
    ivb=("ivb_mean", "mean"),
    arm_angle_med=("arm_angle_median", "mean"),
    submarine_pct=("submarine_pct", "mean"),
)


def cohort_compare(traj: pd.DataFrame, role: str) -> pd.DataFrame:
    sub = traj[traj["role"] == role]
    agg = sub.groupby(["cohort", "bucket"], observed=True).agg(**AGG_SPEC).reset_index()
    labels = BUCKET_LABELS_BY_ROLE[role]
    agg["bucket"] = pd.Categorical(agg["bucket"], categories=labels, ordered=True)
    return agg.sort_values(["cohort", "bucket"])


def deltas(agg: pd.DataFrame) -> pd.DataFrame:
    metrics = [k for k in AGG_SPEC.keys() if k != "n"]
    p = agg.pivot_table(index="bucket", columns="cohort", values=metrics, observed=True)
    out = pd.DataFrame(index=p.index)
    for m in metrics:
        if ("TJ" in p[m].columns) and ("control" in p[m].columns):
            out[m] = p[m]["TJ"] - p[m]["control"]
    return out


def main() -> None:
    tj_sample_raw = _pick()
    tj_sample = attach_tj_bref(tj_sample_raw)
    print(f"TJ sample with bref: {len(tj_sample)} / {len(tj_sample_raw)}")
    print(f"  by role: {tj_sample['role'].value_counts().to_dict()}")
    print(f"  multi-TJ: {tj_sample['is_multi_tj'].sum()}")

    matched = pd.read_parquet(_matched_path())
    ctrl_sample = build_control_sample_df(matched)
    print(f"control sample: {len(ctrl_sample)} unique (pitcher, anchor) pulls")
    print(f"  by role: {ctrl_sample['role'].value_counts().to_dict()}")

    print("\nbuilding trajectories...")
    tj_traj = build_all(tj_sample).assign(cohort="TJ")
    ctrl_traj = build_all(ctrl_sample).assign(cohort="control")
    traj = pd.concat([tj_traj, ctrl_traj], ignore_index=True)

    print(f"\ntotal trajectory rows: {len(traj)}")
    print(f"  TJ pitchers with any data: {tj_traj['player'].nunique()}")
    print(f"  control pitchers with any data: {ctrl_traj['player'].nunique()}")

    for role in ("SP", "RP"):
        print(f"\n\n========================= {role} =========================")
        agg = cohort_compare(traj, role)
        print(agg.to_string(index=False))
        print(f"\n--- {role}: TJ minus control gap (positive => TJ higher) ---")
        print(deltas(agg).to_string())

    print("\n\n=== velo change within cohort (most recent bucket vs oldest) ===")
    for role in ("SP", "RP"):
        labels = BUCKET_LABELS_BY_ROLE[role]
        agg = cohort_compare(traj, role)
        span = agg.pivot_table(index="cohort", columns="bucket",
                                values="fb_velo", observed=True)
        oldest, newest = labels[-1], labels[0]
        if oldest in span.columns and newest in span.columns:
            span = span[[oldest, newest]].copy()
            span[f"change_{newest}_minus_{oldest}"] = span[newest] - span[oldest]
            print(f"\n{role}:")
            print(span.to_string())

    print("\n\n=== multi-TJ vs single-TJ within TJ cohort ===")
    multi_split = tj_traj.copy()
    multi_split["multi_group"] = multi_split["is_multi_tj"].map({True: "multi", False: "single"})
    for role in ("SP", "RP"):
        sub = multi_split[multi_split["role"] == role]
        if sub.empty:
            continue
        labels = BUCKET_LABELS_BY_ROLE[role]
        m_agg = sub.groupby(["multi_group", "bucket"], observed=True).agg(
            n=("player", "nunique"),
            fb_velo=("fb_velo_mean", "mean"),
            spin=("spin_rate_mean", "mean"),
            breaking_pct=("breaking_pct", "mean"),
            arm_angle_med=("arm_angle_median", "mean"),
            submarine_pct=("submarine_pct", "mean"),
        ).reset_index()
        m_agg["bucket"] = pd.Categorical(m_agg["bucket"], categories=labels, ordered=True)
        m_agg = m_agg.sort_values(["multi_group", "bucket"])
        print(f"\n{role}:")
        print(m_agg.to_string(index=False))

    print("\n\n=== submariner check: pitcher-level arm angle medians ===")
    # one row per (pitcher, anchor), using the most-populated bucket
    p_level = (
        traj.dropna(subset=["arm_angle_median"])
            .sort_values("pitches", ascending=False)
            .groupby(["cohort","role","player","mlbamid"])
            .first()
            .reset_index()
    )
    p_level["is_submarine"] = p_level["arm_angle_median"] < 25
    print("count of submarine-style pitchers (arm angle median < 25 deg):")
    print(p_level.groupby(["cohort","role"])["is_submarine"].agg(["sum","size"]).to_string())


if __name__ == "__main__":
    main()
