"""End-to-end spike report: TJ vs control trajectories and design implications."""
from __future__ import annotations

import pandas as pd

from features import BUCKET_LABELS, build_all
from pull_controls import CONTROLS, ANCHOR
from sample import pick_sample

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", "{:.2f}".format)


def classify_role(traj: pd.DataFrame) -> dict[str, str]:
    """Heuristic: median pitches/app >= 50 -> SP, else RP."""
    out = {}
    for player, g in traj.groupby("player"):
        out[player] = "SP" if g["pitches_per_app"].median() >= 50 else "RP"
    return out


def main() -> None:
    tj_sample = pick_sample()
    control_sample = pd.DataFrame([
        {"player": n, "mlbamid_int": m, "surgery_date": ANCHOR,
         "throws": t, "age": a, "tj_count": 0, "tj_number": 0, "is_multi_tj": False}
        for (n, m, _r, t, a) in CONTROLS
    ])

    tj_traj = build_all(tj_sample).assign(cohort="TJ")
    ctrl_traj = build_all(control_sample).assign(cohort="control")
    traj = pd.concat([tj_traj, ctrl_traj], ignore_index=True)

    roles = classify_role(traj)
    traj["role"] = traj["player"].map(roles)

    print("=== sample composition ===")
    comp = traj.groupby(["cohort", "role"])["player"].nunique().unstack(fill_value=0)
    print(comp.to_string())

    print("\n=== aggregate trajectories by cohort x role ===")
    agg = traj.groupby(["cohort", "role", "bucket"], observed=True).agg(
        n=("player", "nunique"),
        fb_velo=("fb_velo_mean", "mean"),
        fb_velo_p95=("fb_velo_p95", "mean"),
        breaking_pct=("breaking_pct", "mean"),
        pit_per_app=("pitches_per_app", "mean"),
        spin=("spin_rate_mean", "mean"),
        extension=("extension_mean", "mean"),
        ivb=("ivb_mean", "mean"),
    ).reset_index()
    # reorder buckets
    agg["bucket"] = pd.Categorical(agg["bucket"], categories=BUCKET_LABELS, ordered=True)
    agg = agg.sort_values(["cohort", "role", "bucket"])
    print(agg.to_string(index=False))

    print("\n=== TJ vs control: T-3 vs T-24 deltas by role ===")
    print("(positive value = TJ pitchers higher than control in that bucket)")
    snap = agg.pivot_table(
        index=["role", "bucket"], columns="cohort",
        values=["fb_velo", "fb_velo_p95", "breaking_pct", "pit_per_app", "spin", "extension"],
        observed=True,
    )
    print(snap.to_string())

    print("\n=== window coverage diagnostic ===")
    cov = traj.pivot_table(index="player", columns="bucket",
                            values="pitches", aggfunc="first", observed=True)
    cov = cov[BUCKET_LABELS]
    print("pitches per bucket per pitcher (0 = no data in that window):")
    print(cov.fillna(0).astype(int).to_string())
    print("\nfraction of pitcher-buckets with <50 pitches (too noisy):")
    sparse = (cov.fillna(0) < 50).mean()
    print(sparse.to_string())

    print("\n=== multi-TJ subgroup (descriptive only — n is tiny) ===")
    multi = tj_traj[tj_traj["is_multi_tj"]]
    if not multi.empty:
        m_agg = multi.groupby("bucket", observed=True).agg(
            n=("player", "nunique"),
            fb_velo=("fb_velo_mean", "mean"),
            spin=("spin_rate_mean", "mean"),
            breaking_pct=("breaking_pct", "mean"),
        ).reindex(BUCKET_LABELS)
        print(m_agg.to_string())

    print("\n=== age distribution (informs matching tolerance) ===")
    print("TJ sample ages:    ", sorted(tj_sample["age"].dropna().astype(int).tolist()))
    print("control sample:    ", sorted(control_sample["age"].astype(int).tolist()))


if __name__ == "__main__":
    main()
